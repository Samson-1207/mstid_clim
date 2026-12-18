# MSTID climatology

Install the package in the Python environment you plan to use with `python -m pip install .`.

## Server setup

Copy the [GeospaceLAB config template](server/geospacelab/config.toml) to
`~/.geospacelab/config.toml` as the account that will run the job. Set `data_root_dir` to
the absolute path of an existing, writable directory and fill in your name, email and affiliation.
If the account already has a config, add or update those fields in place.
The analysis stores its own inputs and outputs under `--work-dir`.
[GeospaceLAB configuration](https://geospacelab.readthedocs.io/en/latest/installation.html)

## Run unattended

Run one day in the foreground to verify downloads and disk usage before launching the full range.

```bash
mstid-clim --start-date 2020-02-13 --end-date 2020-02-13 \
  --stations-csv nordic_gnss_sites.csv --work-dir /path/to/mstid_data
```

Use the server's batch scheduler when available, or launch from the shell with `nohup`.

```bash
nohup mstid-clim --start-date 2020-02-13 --end-date 2020-02-29 \
  --stations-csv nordic_gnss_sites.csv --work-dir /path/to/mstid_data \
  --resume </dev/null >mstid-clim.log 2>&1 &
```

The job retries transient network failures. If the process stops, rerun with the same
inputs and `--resume` to reuse completed daily tables and cached grids. The station CSV
should stay fixed for the work directory. Check `mstid-clim.log` and the monthly status CSVs
for failed or missing days. Use `--no-download` when running entirely from a local cache.
