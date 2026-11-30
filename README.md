## LAION replication (re:vision)

This fork replicates Figures 2, 4 and 5 on LAION-fmri instead of NSD, with
generalization tests and an NSD control. The analysis pipeline is unchanged.

**Code changes:** `src/lib/datasets/laion.py` (LAION loader, same structure as the NSD loader),
`src/lib/spectra/` (optional predefined train/test splits), `src/lib/datasets/nsd.py` (xarray fixes).

**Scripts** (`manuscript/scripts-laion/`, figures in `manuscript/figures-laion/`):

| Report figure | Script |
|---|---|
| 3.1 (orig. Fig 2) | `general_region_laion.py` |
| 3.2 (orig. Fig 5) | `visual_regions_laion.py` |
| 3.3 (orig. Fig 4) | `cross_correlations_laion.py` |
| 4.1–4.3, 7.1 | `general_region_laion_generalization.py {tau, cluster, ood}` |
| 7.3 | `general_region_nsd_b3_matched.py` |
| 7.3 | `general_region_nsd_b3_full.py` |



Scripts print per-subject p-values for each rank bin.

**Setup:** additionally set `BONNER_DATASETS_HOME`, `BONNER_CACHING_HOME` and
`AWS_EC2_METADATA_DISABLED=true`. With newer xarray, patch `bonner/datasets/allen2021_natural_scenes/_data.py`
line 210: `stimuli.drop_indexes("presentation").coords` → `stimuli.coords if coord != "presentation"`.
