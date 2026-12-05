# Remote job queue

`tools/job_runner.sh`, running in WSL on the GPU desktop, pulls this repo every couple of
minutes and runs the oldest `jobs/pending/*.sh` from the repo root, with `$OUT` set to a new
`results/<timestamp>_<job>/` folder. It then moves the job to `jobs/done/` and pushes:

- `results/.../STATUS`   running / ok / failed (exit n) / timeout
- `results/.../env.txt`  commit, Julia version, GPU, start and finish times
- `results/.../log.txt`  everything the job printed
- anything the job wrote to `$OUT` (CSV files, test output, ...)

To queue work: add `jobs/pending/NNN_name.sh` (numbered so they run in order), commit, push.
Jobs run through `julia --project=@gpu`, which has this repo `Pkg.develop`ed, so they always
use the code at the commit they were pulled with.
