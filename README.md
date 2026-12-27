# Topology-Informed Sensor Restoration after Sensor Loss in Structural Health Monitoring

Which sensor should be repaired first after several sensors fail? This study models the 58 sensors at the Hell Bridge Test Arena (HBTA) as a graph with 122 links. It ranks repairs by the coverage they restore for the least observable damage locations. The analysis compares the model with measured vibration responses for eight controlled damage states.

## Reproduce the study

Use Python 3.12 and PowerShell from the repository root. In a new environment, run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
.\reproduce.ps1
```

The first run downloads [hbta-inputs.zip](https://github.com/chungntu/hbta-topology-informed-sensor-restoration/releases/download/v1.0.0/hbta-inputs.zip) (215 MB). For offline use, place the archive in `data/` before running the script. The [manifest](verification/inputs.json) records SHA-256 checksums for the archive and all seven files. The script reuses verified inputs on later runs.

The archive contains prepared spectra and detector state arrays, one table of single-sensor outages and four partitions of paired-outage results. These are derived inputs. The original HBTA recordings are outside this package. Reproduction begins with the processed arrays and stored outage measurements.

## Check the results

A successful run prints `SCIENTIFIC_RESULTS_VERIFIED`. The checks cover the response-weight matrix, repair order and coverage in four outage scenarios, DS1 restoration correlations, and link-level correlations and location ranks across DS1 to DS8. The script also checks confidence intervals where available.

- [Study outputs](studies/topology_sensor_placement_hbta/README.md) include the generated figures and numerical results.
- `outputs/generated_tables/` and `outputs/multistate_tables/` contain the LaTeX tables.
- [Verification](scripts/verify_results.py) can be run again with `python scripts/verify_results.py`.

## Additional analyses

After the main run, use the scripts in [analyses](analyses/) to examine alternative weights, non-overlapping windows, sensor influence and larger outages. For example,

```powershell
$env:PYTHONPATH = "$PWD\src"
python analyses/check_closed_form.py .
python analyses/alpha_locality.py .
python analyses/sequence_ablation.py
python analyses/sequence_set_overlap.py
```

The first two commands take the repository root as an argument. Additional analyses may take longer than the main run.

See [LICENSE](LICENSE) and [pipeline provenance](src/hbta_pipeline/PROVENANCE.md).
