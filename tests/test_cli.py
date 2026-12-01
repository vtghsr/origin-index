"""Check the public tools with temporary inputs; no benchmark files are stored."""
import math
import os
from pathlib import Path
import random
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
ORIGIN = Path(os.environ.get("ORIGIN_BINARY", ROOT / "origin"))
FIELDS = [
    "Num of intervals", "Domain size", "Avg interval extent [%]",
    "Optimizations", "Index size [Bytes]", "Indexing time [secs]",
    "Num of runs per query", "Num of queries", "Avg query extent [%]",
    "Total result [XOR]", "Total querying time [secs]",
    "Avg querying time [secs]", "Throughput [queries/sec]",
]


def run(binary, args, success=True):
    result = subprocess.run([str(binary), *map(str, args)], capture_output=True, text=True)
    assert (result.returncode == 0) == success, (args, result.returncode, result.stdout, result.stderr)
    if success:
        assert not result.stderr, result.stderr
    else:
        assert not result.stdout and result.stderr.startswith("Error:"), result
    return result.stdout


def write_intervals(path, intervals):
    path.write_text("".join(f"{start} {end}\n" for start, end in intervals))


def check_report(text, records, queries, runs):
    headings = [line for line in text.splitlines() if line and ":" not in line]
    assert headings == ["Input", "Index", "Queries"], headings
    pairs = [line.strip().split(":", 1) for line in text.splitlines() if ":" in line]
    assert [name.strip() for name, _ in pairs] == FIELDS
    values = {name.strip(): value.strip() for name, value in pairs}
    assert int(values["Num of intervals"]) == len(records)
    assert int(values["Num of queries"]) == len(queries)
    assert int(values["Num of runs per query"]) == runs
    assert values["Optimizations"] == "ALL"
    assert int(values["Index size [Bytes]"]) > 0
    domain = max(end for _, end in records) - min(start for start, _ in records)
    assert int(values["Domain size"]) == domain
    for field, intervals in [("Avg interval extent [%]", records), ("Avg query extent [%]", queries)]:
        expected = sum(end - start for start, end in intervals) * 100 / len(intervals) / domain if domain else 0
        assert math.isclose(float(values[field]), expected, abs_tol=1e-6)
    total = 0
    for left, right in queries:
        checksum = 0
        for identifier, (start, end) in enumerate(records):
            if start <= right and end >= left:
                checksum ^= identifier
        total += checksum
    assert int(values["Total result [XOR]"]) == total, (values, total)
    for field in FIELDS:
        if field != "Optimizations":
            assert math.isfinite(float(values[field])) and float(values[field]) >= 0
    total_time = float(values["Total querying time [secs]"])
    avg_time = float(values["Avg querying time [secs]"])
    assert abs(total_time - len(queries) * avg_time) <= (len(queries) + 1) * 1e-9
    return values


def main():
    assert "Usage:" in run(ORIGIN, ["--help"])
    rng = random.Random(2026)
    records = [(0, 0), (0, 0), (7, 7), (7, 14), (64, 128), (64, 128)]
    records += [(start, start + rng.randrange(256)) for start in (rng.randrange(512) for _ in range(300))]
    queries = [(0, 0), (7, 7), (7, 14), (64, 128), (128, 128), (0, 1024),
               (1024, 2048), (0, 2147483646), (2147483646, 2147483646)]
    queries += [tuple(sorted((rng.randrange(1024), rng.randrange(1024)))) for _ in range(80)]
    with tempfile.TemporaryDirectory(prefix="origin-test-") as folder:
        folder = Path(folder)
        data, query = folder / "intervals.txt", folder / "queries.txt"
        write_intervals(data, records)
        write_intervals(query, queries)
        for width, alpha in [(1, 1), (7, 2), (32, 4), (64, 16), (128, 255)]:
            for policy in ["adaptive", "legacy", "binary"]:
                sizes = []
                for runs in [1, 2]:
                    output = run(ORIGIN, ["-w", width, "-a", alpha, "-r", runs,
                                          "--summary-policy", policy, data, query])
                    sizes.append(check_report(output, records, queries, runs)["Index size [Bytes]"])
                assert sizes[0] == sizes[1]
        zero_summary = run(ORIGIN, ["-w", 64, "-a", 4, "-o", "ALL",
                                   "--summary-bucket-mb", 0, "--summary-total-mb", 0, data, query])
        check_report(zero_summary, records, queries, 1)
        for bad in [[], ["-w", 0, "-a", 1], ["-w", 1, "-a", 256],
                    ["-w", 2147483647, "-a", 2], ["-w", "1x", "-a", 1],
                    ["-w", 1, "-a", 1, "-r", 0], ["-w", 1, "-a", 1, "-o", "OTHER"],
                    ["-w", 1, "-a", 1, "--summary-policy", "unknown"]]:
            run(ORIGIN, [*bad, data, query], success=False)
        run(ORIGIN, ["-w", 64, "-a", 4, folder / "missing.txt", query], success=False)
        for invalid in ["", " \n", "1\n", "1 2 3\n", "-1 2\n", "5 4\n", "1 2147483647\n", "1.5 2\n"]:
            bad_file = folder / "bad.txt"
            bad_file.write_text(invalid)
            run(ORIGIN, ["-w", 64, "-a", 4, bad_file, query], success=False)
            run(ORIGIN, ["-w", 64, "-a", 4, data, bad_file], success=False)
        write_intervals(data, [(2147483646, 2147483646)])
        run(ORIGIN, ["-w", 64, "-a", 4, data, query], success=False)
        records = [(10, 10)] * 5
        write_intervals(data, records)
        check_report(run(ORIGIN, ["-w", 64, "-a", 4, data, query]), records, queries, 1)
    print("CLI output, checksums and input validation passed.")


if __name__ == "__main__":
    main()
