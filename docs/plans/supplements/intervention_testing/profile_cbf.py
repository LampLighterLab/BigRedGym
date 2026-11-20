"""Diagnostic split-stage timing; never use the instrumented runner's latency."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--repeats", type=int, default=10)
    cli.add_argument("--compare-legacy-prepare", action="store_true")
    options, runner_args = cli.parse_known_args()
    if options.repeats < 1:
        raise ValueError("repeats must be positive")
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    import torch

    from learning.intervention.cbf import CBFController
    from learning.intervention.helpers.jax_artifacts import to_jax, to_torch
    from learning.intervention.helpers.observations import Go2TrotAdapter
    from scripts.test_intervention import parser, run

    args = parser().parse_args(runner_args + ["--output", str(options.output)])
    if args.method != "cbf" or args.batch_size != 1:
        raise ValueError("this attribution trial requires CBF B=1")
    rows = []
    captures = []
    warmed = False
    compiled = None
    original_action = CBFController.action
    original_capture = Go2TrotAdapter.capture

    def sync(value=None):
        if value is not None:
            jax.block_until_ready(value)
        torch.cuda.synchronize(args.device)

    def measure(fn, *values):
        samples = []
        result = None
        for _ in range(options.repeats):
            sync()
            start = perf_counter()
            result = fn(*values)
            sync(result)
            samples.append(1000 * (perf_counter() - start))
        return result, {
            "p50_ms": float(np.median(samples)),
            "p95_ms": float(np.percentile(samples, 95)),
            "max_ms": max(samples),
            "samples_ms": samples,
        }

    def capture(adapter):
        if not warmed:
            return original_capture(adapter)
        result, timing = measure(original_capture, adapter)
        captures.append(timing)
        return result

    @torch.no_grad()
    def action(controller, inputs):
        nonlocal warmed, compiled
        if not warmed:
            result = original_action(controller, inputs)
            warmed = True
            return result

        row = {"state_index": len(rows), "stages": {}}
        stages = row["stages"]
        # Benchmark production before attribution, alternating old/new order.
        cache_before = controller.solve._cache_size()
        if options.compare_legacy_prepare:

            def legacy_prepare(snapshot):
                def convert(values):
                    return {
                        name: to_jax(
                            value, jnp.float64 if value.is_floating_point() else None
                        )
                        for name, value in values.items()
                    }

                return {
                    "integration": convert(snapshot.native.integration),
                    "parameters": convert(snapshot.native.model_parameters),
                    "task": convert(snapshot.task),
                }

            model = controller.model
            optimized_prepare = model.prepare
            order = ["optimized", "legacy"]
            if len(rows) % 2:
                order.reverse()
            row["comparison_order"] = order
            outputs = {}
            contexts = {}
            try:
                for variant in order:
                    model.prepare = (
                        optimized_prepare if variant == "optimized" else legacy_prepare
                    )
                    sync(original_action(controller, inputs))
                    key = (
                        "whole_action"
                        if variant == "optimized"
                        else "legacy_whole_action"
                    )
                    outputs[variant], stages[key] = measure(
                        original_action, controller, inputs
                    )
                for variant in order:
                    prepare_fn = (
                        optimized_prepare if variant == "optimized" else legacy_prepare
                    )
                    contexts[variant], stages[f"{variant}_model_prepare"] = measure(
                        prepare_fn, inputs.prediction_state
                    )
            finally:
                model.prepare = optimized_prepare
            output, old_output = outputs["optimized"], outputs["legacy"]
            new_context, old_context = contexts["optimized"], contexts["legacy"]
            assert jax.tree.structure(new_context) == jax.tree.structure(old_context)
            for new, old in zip(
                jax.tree.leaves(new_context), jax.tree.leaves(old_context)
            ):
                np.testing.assert_array_equal(np.asarray(new), np.asarray(old))
            torch.testing.assert_close(output.action, old_output.action, atol=0, rtol=0)
            row["legacy_optimized_exact_parity"] = True
        else:
            output, stages["whole_action"] = measure(
                original_action, controller, inputs
            )
        row["production_jit_cache_before_after"] = [
            cache_before,
            controller.solve._cache_size(),
        ]
        nominal, stages["nominal_torch"] = measure(controller._nominal, inputs)

        def prepare():
            return (
                {
                    "current_q_obs": to_jax(inputs.q_obs, jnp.float64),
                    "state": controller.model.prepare(inputs.prediction_state),
                },
                to_jax(nominal, jnp.float64),
            )

        (context, initial), stages["input_exchange_and_conversion"] = measure(prepare)
        if compiled is None:
            optimizer = optax.adam(controller.adam.learning_rate)

            def update(a, state, loss, gradient, finite, nominal_action):
                valid = jnp.isfinite(loss) & jnp.all(jnp.isfinite(gradient), axis=-1)
                changes, state = optimizer.update(
                    jnp.where(valid[:, None], gradient, 0), state, a
                )
                proposal = optax.apply_updates(a, changes)
                valid = valid & jnp.all(jnp.isfinite(proposal), axis=-1)
                finite = finite & valid
                return (
                    jnp.where(finite[:, None], proposal, nominal_action),
                    state,
                    finite,
                )

            # B=1 gives the same Adam moments as the independent production vmap.
            state = optimizer.init(initial)
            finite = jnp.ones((1,), dtype=bool)
            grad_fn = jax.jit(jax.vmap(controller.objective.value_and_grad))
            value_fn = jax.jit(jax.vmap(controller.objective.evaluate))
            update_fn = jax.jit(update)
            init_fn = jax.jit(optimizer.init)
            # Compile explicitly, outside stage timings. These executables cannot
            # retrace for each state; values remain dynamic inputs.
            compile_start = perf_counter()
            grad_fn = grad_fn.lower(context, initial, initial).compile()
            value_fn = value_fn.lower(context, initial, initial).compile()
            init_fn = init_fn.lower(initial).compile()
            update_fn = update_fn.lower(
                initial, state, jnp.zeros((1,)), initial, finite, initial
            ).compile()
            compiled = grad_fn, value_fn, update_fn, init_fn
            row["attribution_compile_seconds"] = perf_counter() - compile_start

        grad_fn, value_fn, update_fn, init_fn = compiled
        state = init_fn(initial)
        a = initial
        finite = jnp.ones((1,), dtype=bool)
        # Warm separately compiled functions; do not count first executable use.
        loss, gradient = grad_fn(context, initial, a)
        sync(update_fn(a, state, loss, gradient, finite, initial))
        sync(value_fn(context, initial, a))
        _, stages["optimizer_initialization"] = measure(init_fn, initial)
        for i in range(controller.adam.updates):
            (loss, gradient), stages[f"iteration_{i + 1}_objective_gradient"] = measure(
                grad_fn, context, initial, a
            )
            (_, stages[f"iteration_{i + 1}_objective_only"]) = measure(
                value_fn, context, initial, a
            )
            (a, state, finite), stages[f"iteration_{i + 1}_adam_and_checks"] = measure(
                update_fn, a, state, loss, gradient, finite, initial
            )
        final, stages["final_objective_residuals"] = measure(
            value_fn, context, initial, a
        )

        def output_exchange():
            return (
                to_torch(a).to(dtype=controller.config.dtype),
                to_torch(finite),
                to_torch(final.loss),
                to_torch(final.conditions.current_margin),
                to_torch(final.conditions.forward_residual),
            )

        _, stages["output_exchange_only"] = measure(output_exchange)
        error = float(torch.max(torch.abs(to_torch(a).float() - output.action)).item())
        row["split_vs_production_action_max_abs"] = error
        if not torch.allclose(to_torch(a).float(), output.action, atol=1e-6, rtol=1e-6):
            raise AssertionError("split-stage action differs from production")
        rows.append(row)
        return output

    CBFController.action = action
    Go2TrotAdapter.capture = capture
    try:
        run(args)
    finally:
        CBFController.action = original_action
        Go2TrotAdapter.capture = original_capture
        if options.output.exists():
            report = {
                "warning": "Runner latency is instrumented; use stage-profile.json. "
                "Split-stage times change fusion and include synchronization; "
                "objective-only is a separate probe, not extra Adam work. "
                "Production action timing excludes separately reported capture. "
                "This trial does not compare historical investigation snapshots.",
                "repeats": options.repeats,
                "capture": captures,
                "states": rows,
            }
            (options.output / "stage-profile.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n"
            )
            for row in rows:
                print(
                    json.dumps(
                        {
                            "state": row["state_index"],
                            "cache": row["production_jit_cache_before_after"],
                            "action_error": row["split_vs_production_action_max_abs"],
                            "p50_ms": {
                                k: v["p50_ms"] for k, v in row["stages"].items()
                            },
                        }
                    )
                )


if __name__ == "__main__":
    main()
