# Physics-Guided Calibrated Localization of Methane Sources

Presented @ IEEE MIT URTC 2026.

Neural networks locate a methane leak from sensor-mast readings and
return a region that contains the true source 90% of the time. Adding
physics-based input maps makes those regions smaller.

## Structure

```
simulator/       methane plume simulator and data generation
localization/    networks, physics maps, conformal calibration,
                 training, results table
config/          model, training and seed settings
results/         the paper's Table 1 numbers (paired_wind.json)
```

## Reproduce

Install Python 3.12 and the requirements:

```bash
pip install -r requirements.txt
```

Print Table 1 from the committed results (no data or GPU needed):

```bash
python localization/table1_from_results_json.py
```

Regenerate everything from scratch (needs a CUDA GPU):

```bash
bash simulator/generate_data.sh       # data and physics maps
bash localization/train_chain.sh 0    # training, first half
bash localization/train_chain.sh 1    # training, second half
python localization/table1_from_audits.py
```

Data generation is deterministic, so the benchmark regenerates
identically. Generated files go to `data/`; set `CSR_DATA_DIR` to put
them elsewhere. `env.sh` is specific to the cluster the paper was run
on and can be ignored elsewhere.
