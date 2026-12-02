"""Deployment interface for the estimator-based Go2Osc policy."""

from go2_deploy.custom_implementation.go2osc_phase1_custom import Go2OscPhase1Custom


class CustomDeployConfig(Go2OscPhase1Custom):
    pass


_impl = CustomDeployConfig()
get_custom_buffers_dict = _impl.get_custom_buffers_dict
update_custom_buffers = _impl.update_custom_buffers
get_custom_obs_pieces = _impl.get_custom_obs_pieces
validate_hardware = _impl.validate_hardware
validate_action = _impl.validate_action
