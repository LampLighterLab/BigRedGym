"""Summarize warmed decision ranges in an exported Nsight Systems SQLite trace."""

import argparse
import json
from pathlib import Path
import sqlite3


def summarize(path):
    connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        ranges = connection.execute(
            "SELECT start, end FROM NVTX_EVENTS "
            "WHERE text = 'intervention.decision' OR textId IN "
            "(SELECT id FROM StringIds WHERE value = 'intervention.decision')"
        ).fetchall()
        if not ranges:
            raise ValueError("trace contains no intervention.decision ranges")
        kinds = {
            row[0]: row[2]
            for row in connection.execute("SELECT * FROM ENUM_CUDA_MEMCPY_OPER")
        }
        result = []
        for start, end in ranges:
            copies = connection.execute(
                "SELECT copyKind, COUNT(*), SUM(bytes), MAX(bytes) "
                "FROM CUPTI_ACTIVITY_KIND_MEMCPY "
                "WHERE start >= ? AND end <= ? GROUP BY copyKind",
                (start, end),
            ).fetchall()
            synchronizations = connection.execute(
                "SELECT s.value, COUNT(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME r "
                "JOIN StringIds s ON s.id = r.nameId "
                "WHERE r.start >= ? AND r.end <= ? "
                "AND (s.value LIKE '%Synchronize%' OR s.value LIKE '%WaitEvent%') "
                "GROUP BY s.value",
                (start, end),
            ).fetchall()
            partial = connection.execute(
                "SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_MEMCPY "
                "WHERE start < ? AND end > ? AND NOT (start >= ? AND end <= ?)",
                (end, start, start, end),
            ).fetchone()[0]
            result.append(
                {
                    "profiled_range_ms": (end - start) / 1e6,
                    "copies": {
                        kinds[k]: {"count": n, "bytes": b, "max_bytes": m}
                        for k, n, b, m in copies
                    },
                    "synchronizations_and_event_waits": dict(synchronizations),
                    "boundary_overlapping_copies_not_counted": partial,
                }
            )
        return {"source": str(path), "decisions": result}
    finally:
        connection.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    print(json.dumps(summarize(parser.parse_args().trace), indent=2))
