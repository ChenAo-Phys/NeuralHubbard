# Fig. S27: training curves of the competing NN-GPEPS states

t' = -0.2, U = 8, 1/8 doping on the 24x24 torus (252 + 252 electrons). One file per state, named as
in [`weights/`](../../../weights/README.md):

| file | state | initialized from |
| --- | --- | --- |
| `tpm02_L24_nngpeps_init16.csv` | L = 8n branch | weights optimized on 16x16 |
| `tpm02_L24_nngpeps_init12.csv` | L = 6n branch | weights optimized on 12x12 |

Columns: `stage` (`unprojected`, then `projected` under the 8-element symmetry projection),
`step` (counted from 0 within each stage), and the training-batch `E_per_site`, its standard error
`E_err_per_site` and `var_per_site`. The figure places each projected stage after its own
unprojected stage on one step axis and draws running means over 25 steps, restarted at the
projection.

| state | unprojected steps | projected steps |
| --- | ---: | ---: |
| `tpm02_L24_nngpeps_init16` | 958 | 416 |
| `tpm02_L24_nngpeps_init12` | 1039 | 353 |

The last 100 unprojected steps of each state are also the `training_traces/` of
[Table S4](../tableS4_energy_benchmarks/README.md), there as total energies.

`code/plots/gpeps_training_L24.py` redraws the figure.
