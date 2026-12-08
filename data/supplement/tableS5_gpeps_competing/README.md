# Table S5: competing NN-GPEPS states at t' = -0.2

`tableS5.csv`: the rows of Table S5 (SM Sec. IX), U = 8, 1/8 doping, 12x12 and 24x24 tori.

- As printed: `E_per_site`, `Delta_SC2_x1e3` (10^3 Delta_SC^2) and `M2_str`, with last-digit
  uncertainties in parentheses, and the stripe wavevector `q_over_pi` of M2_str. Every 24x24 state
  (both NN-GPEPS branches, the Pfaffian backflow and the BCS backflow) appears twice, at
  q = pi/6 and pi/4. The Pfaffian backflow M2_str follows from the C_s map in
  [`figS22_real_space_corr_tpm02_24x24_pfaffian`](../real_space_corr/README.md).
- `*_unrounded`, `*_err`: the NN-GPEPS values and uncertainties before rounding.
- `state`: `tpm02_L12_nngpeps`, `tpm02_L24_nngpeps_init16`, `tpm02_L24_nngpeps_init12`, or
  `tpm02_L24_pfaffian`.
- BCS backflow rows are from Rende et al. (arXiv:2608.12465), with Delta_SC^2 and M2_str obtained
  as described for Fig. 4; see `source` and the
  [Fig. 4 README](../../fig4_order_params_tpm02/README.md).
- `spin_map_L12.npz`: C_s of `tpm02_L12_nngpeps` behind its M2_str, in the format of
  [`spin_maps_L24.npz`](../figS28_gpeps_real_space_comparison/README.md): `Cs`, `Cs_err`, shape
  (12, 12), and the per-sweep `Cs_sweeps`, shape (64, 12, 12).
