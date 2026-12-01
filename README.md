# ORIGIN

ORIGIN for interval range queries.
This repository contains the production ALL implementation (`OriginIndex`), its
parameter selector, and correctness tests. 

## Build and run

Requirements: a C++14 compiler (GCC or Clang) and Make on Linux or macOS.
No third-party C++ libraries are required.

```sh
make -j4
./origin -w 115693 -a 4 -r 10 samples/BOOKS.dat samples/BOOKS_qe0.1%_qn10K.qry
```

`-w` is the partition width, `-a` is the materialization interval,
and `-r` is the number of repetitions per query (default: 1). Both `-w` and
`-a` are required. 



## Report and measurement

A successful benchmark prints only the `Input`, `Index`, and `Queries`
sections, including interval/query counts and extents, `Optimizations: ALL`,
index-owned bytes, construction time, XOR result, query times, and throughput.





## Parameter selection

Use `scripts/select_adaptive_cost.py` for adaptive cost-based selection. It
requires Python 3.9+ and NumPy:

```sh
python3 -m pip install -r requirements.txt
```

Generate the type-size description on the benchmark machine, using the same
compiler and build flags as the index. `make` also builds `origin-layout`:

```sh
mkdir -p output/memory-model
./origin-layout > output/memory-model/layout-server.json
```

Then run the selector with the same options as the research implementation:

```sh
python3 scripts/select_adaptive_cost.py samples/BOOKS.dat \
  --search-mode adaptive \
  --alphas 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 \
  --budget-mib 70.57501220703125 \
  --extent-pct 0.1 \
  --summary-bucket-mib 64 \
  --summary-total-mib 256 \
  --layout-json output/memory-model/layout-server.json \
  --output output/selection-book-structured-adaptive1130.json
```

The selector uses dataset statistics and the specified query extent; it does
not execute queries or build candidate indexes. `--layout-json` enables the
structural estimate of index-owned bytes. Generate this file for the current
source and target compiler; the loader also accepts the former index type name
in existing schema-1 server exports.

The JSON report's `selected.w` and `selected.a` are the `-w` and `-a` values for
`origin`. Keep the summary budgets consistent between selection and benchmarking.
The selector writes JSON and a companion CSV; both are generated outputs, not
repository inputs. Without `--layout-json`, it uses the heuristic memory model.

Adaptive mode defaults to `--alpha-policy first-feasible` and uses heuristic
stopping rules. Use `--search-mode exhaustive --widths ...` to evaluate an
explicit grid. 

## Notes / TODOs
The following are missing from the current version of the code:
- Updates