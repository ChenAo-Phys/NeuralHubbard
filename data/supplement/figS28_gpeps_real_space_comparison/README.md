# Fig. S28: spin and pairing correlations of the competing NN-GPEPS states

t' = -0.2, U = 8, 1/8 doping. The states are listed in
[`data/README.md`](../../README.md#conventions).

| file | panel | content |
| --- | --- | --- |
| `spin_maps_L24.npz` | (a, b) | `init16_Cs`, `init12_Cs` and their `*_err`, shape (24, 24) indexed by r = (rx, ry), and the per-sweep `*_Cs_sweeps`, shape (64, 24, 24) |
| `pair_corr_shells.csv` | (c) | shell means of C_p against \|r\| for the NN-GPEPS states on 12x12 and 24x24, and the digitized BCS backflow curves |
| `plateaus.csv` | (c) | horizontal segments: `Delta_SC2` drawn from `r_min` = L sqrt(2)/4 to `r_max` = L/sqrt(2) |
| `spin_maps_L24.npz`, [`../tableS5_gpeps_competing/spin_map_L12.npz`](../tableS5_gpeps_competing/) | (d) | S(k) along (pi + q, pi) and (pi, pi + q) is the Fourier transform of the per-sweep `*_Cs_sweeps`, mean and standard error over sweeps |

BCS backflow curves are digitized from Fig. 4 of Rende et al. (arXiv:2608.12465);
their plateaus are the Delta_SC^2 values in `panel_c_orders.csv` of [Fig. 4](../../fig4_order_params_tpm02/).

`code/plots/gpeps_real_space_comparison.py` redraws the figure.
