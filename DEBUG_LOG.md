# DEBUG_LOG

## 2026-12-01: every Stage 2 job crashed on loading ScienceQA in offline mode; a missing feature cache went unnoticed

**Symptom.** All 8 Stage 2 array tasks (T, Runs 1–7) and the baselines job exited with code 1 after 13–31 s. The
Stage 1 job reported COMPLETED. Every log ended in
`ValueError: Couldn't find cache for derek-thomas/ScienceQA for config 'default-fd3ce3cb25c832e5'`, followed by
`Available configs in the cache: ['default-77e53dc87755cfc2', 'default-7b832cb6b53f02ea']`.

**How it was found.** `sacct` showed all of them FAILED. The tail of each log held only the SLURM epilog, so I
printed from `Traceback` onward and counted the distinct error lines across all failed logs: one cause, in every job.

**Cause.**
1. `load_dataset(repo, data_files=...)` writes its cache under a config hash. That hash is computed from the resolved
   data files. The download job ran online, but the training jobs set `HF_DATASETS_OFFLINE=1`. Offline, the same
   `data_files` resolve differently, so the hash differs and the cached copy is never found.
2. The prep job script had no `set -e`. Its `cache --split train/val` steps hit the same error, and the script still
   went on to Stage 1 and exited 0. So the train feature cache that Runs 1–3 need was silently never written.

**Fix.** `load_sqa` now fetches the split's parquet file with `hf_hub_download` (returns the cached path offline),
reads only the allowed columns with `pyarrow`, and filters out rows with no image. No `datasets` cache is involved, so
online and offline jobs, and concurrent jobs, see the same data. Counts are still asserted (6,218 / 2,097). Every job
script now has `set -eo pipefail`. `prep.sbatch` checks that both ScienceQA feature caches have the expected shape and
skips steps already done.
