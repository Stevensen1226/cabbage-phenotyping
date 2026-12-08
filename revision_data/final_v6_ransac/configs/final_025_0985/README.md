# Final frozen configurations

These are normalized copies of the configurations used for the final 2026-11-29 evaluations.

- Frozen ADPV parameters: `min_peak_dist_m = 0.25` and `valley_depth_rel = 0.985`.
- The source configurations originally retained historical defaults (`0.30/0.90`); the final runs applied command-line overrides.
- These copies write the final values directly into each YAML and normalize checkpoint paths to project-relative paths.
- Main configurations: 18.
- HDBSCAN configurations: 8.
- Controlled-ablation configurations: 6.
- Total: 32.

`FINAL_CONFIG_MANIFEST.csv` links every normalized YAML to its source configuration and records its SHA256. `manifest_main_18.json` maps the 18 main model/clustering/refinement combinations to the normalized files.
