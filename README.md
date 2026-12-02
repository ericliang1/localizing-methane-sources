# Physics-Guided Calibrated Localization of Methane Sources

Code for the paper *"Physics-Guided Calibrated Localization of Methane
Sources"*. Presented @ IEEE MIT URTC 2026.

## How it works

- **CH4-T simulator** (`simulator/`): Gaussian-plume methane leak
  scenarios on a 500 m × 500 m site — one super-emitter leak
  (100–500 kg/h), 4–8 point-sensor masts sampling methane and wind every
  minute for 30 minutes, drifting wind, and realistic methane-sensor and
  anemometer error.
- **Localization** (`localization/`): three permutation-invariant
  networks (DeepSets, GNN, Set Transformer) predict a probability map of
  the leak location over a 64 × 64 grid; split conformal calibration
  turns the map into a region that contains the true source 90% of the
  time on average over scenarios.
- **Physics guidance**: from the readings and the measured wind, three
  physics-based input maps are computed — how well a leak at each cell
  explains the readings (source evidence), how visible each cell is to
  the masts (sensor visibility), and how stable the evidence is across
  8 Monte-Carlo draws of plausible true winds (wind sensitivity). The
  maps feed a small zero-initialized convolutional head (10,433
  parameters) added to each network.
- **Result**: coverage holds near 90% while median region radii fall
  from 97–100 / 68–69 / 72–75 m to 73–75 / 61–62 / 64–65 m, and the
  share of scenarios meeting the 50 m localization target rises from
  0–12% to 16–30%. Ranges are min–max over three training seeds on one
  fixed 2,000-scenario test set. "Radius" is the equivalent radius of
  the region, sqrt(area / π), not a distance to the source; the 50 m
  target means a region no larger than a 50 m circle.

## Run

```bash
bash simulator/generate_data.sh       # data + gate + physics maps (GPU)
bash localization/train_chain.sh 0    # training, chain 0 (GPU)
bash localization/train_chain.sh 1    # training, chain 1 (GPU)
python localization/table1_from_audits.py
```

Table 1 straight from the committed results (no data or GPU needed):

```bash
python localization/table1_from_results_json.py
```

## Layout

```
simulator/       plume model, scenario generation, exact posterior, datagen
localization/    networks, physics maps, conformal wrapper, training,
                 table scripts
config/          model, training, conformal and seed settings
results/         the Table 1 numbers (paired_wind.json)
```

Data generation is deterministic from the root seed in
`config/default.yaml`, so the benchmark regenerates identically.
`paths.data_dir` (default `data/`, override with `CSR_DATA_DIR`) sets
where the generated files live. The scenario population (leak rates,
mast counts, noise, wind, split sizes) is set by constants in
`simulator/scenarios.py`; training seeds and epochs are set in
`localization/train_chain.sh`. Requires Python 3.12, PyTorch (CUDA),
numpy, pyyaml. `env.sh` loads the environment on the cluster the paper
was run on; elsewhere it can be deleted or replaced.

## Assumptions and limitations

- **Simulation only.** All results are on simulated scenarios; nothing
  here is validated on field data.
- **Matched physics.** The physics maps are computed with the same
  Gaussian-plume model that generates the data, with only the wind
  perturbed, and true leaks sit at grid-cell centers, the same points
  the maps evaluate. Real plumes will match the model less well, so
  the gain from the maps is an upper bound on what to expect in the
  field.
- **Known nuisance parameters.** The networks and the maps are given
  the true atmospheric stability class and the true sensor noise level.
  Only the wind is treated as uncertain (10° direction and 10% speed
  error per minute).
- **Idealized weather.** Wind is uniform across the site, the plume
  responds instantly to each minute's wind, and the stability class is
  drawn independently of wind speed.
- **No physics-only baseline.** Table 1 compares each network with and
  without the maps; it does not report a region built from the maps
  alone.
- **Marginal coverage.** The 90% guarantee holds on average over
  scenarios drawn from the simulator, not for each scenario
  individually.
