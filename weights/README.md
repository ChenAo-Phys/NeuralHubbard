# Released weights

The nineteen symmetry-projected states of the paper, for the Hubbard model with U = 8 at 1/8 hole
doping on periodic lattices: eleven backflow and NN-fPEPS states and eight NN-GPEPS states. Each
state has two files:

- `<name>.eqx`: the parameters, saved with `equinox.tree_serialise_leaves`. The backflow and
  NN-fPEPS networks are built by `code/states.py`, which also checks the md5 checksum of the file
  (NN-GPEPS: see below).
- `<name>_spins.npz`: 8192 Monte Carlo chains equilibrated under the projected state, stored as
  `bits = np.packbits(spins > 0, axis=-1)` and `shape = (8192, 2N)`. Start sampling from them,
  as `states.make_sampler` does: the striped states thermalize slowly.

Load the backflow and NN-fPEPS states from the `code/` folder with `states.load_state(name)` and
`states.load_spins(name)` (see the [top-level README](../README.md#usage)).

| name | ansatz | lattice | t' | training steps | parameters | E/N | sigma^2/N |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `tp0_16x4_nnfpeps` | NN-fPEPS | 16x4 | 0 | 8500 + 2000 | 4,470,784 | -0.766455(14) | 0.00555(9) |
| `tp0_L16_bcs` | BCS backflow | 16x16 | 0 | 10000 + 5000 | 1,208,320 | -0.75878(2) | 0.0255(20) |
| `tp0_L16_pfaffian` | Pfaffian backflow | 16x16 | 0 | 5000 + 1000 | 1,208,320 | -0.758130(6) | 0.0259(2) |
| `tp0_L16_nnfpeps` | NN-fPEPS | 16x16 | 0 | 5000 + 10000 | 4,470,784 | -0.75851(2) | 0.0256(6) |
| `tp0_L32_bcs` | BCS backflow | 32x32 | 0 | 1000 + 766 | 1,257,472 | -0.75617(1) | 0.046(10) |
| `tp0_L32_nnfpeps` | NN-fPEPS | 32x32 | 0 | 1300 + 800 | 4,470,784 | -0.75677(1) | 0.0346(4) |
| `tpm02_L16_pfaffian` | Pfaffian backflow | 16x16 | -0.2 | 5000 + 1000 | 1,208,320 | -0.74533(1) | 0.0272(5) |
| `tpm02_L16_nnfpeps` | NN-fPEPS | 16x16 | -0.2 | 4700 + 4450 | 4,470,784 | -0.74467(2) | 0.0367(31) |
| `tpm02_L24_pfaffian` | Pfaffian backflow | 24x24 | -0.2 | 5000 + 896 | 1,241,088 | -0.745849(9) | 0.0257(3) |
| `tpm02_L32_pfaffian` | Pfaffian backflow | 32x32 | -0.2 | 903 + 378 | 1,282,048 | -0.745686(7) | 0.0294(5) |
| `tpm02_L32_nnfpeps` | NN-fPEPS | 32x32 | -0.2 | 1200 + 250 | 4,470,784 | -0.74257(2) | 0.0502(7) |
| `tp0_L16_nngpeps_nv3` | NN-GPEPS (N_v = 3) | 16x16 | 0 | 4320 + 1520 | 2,396,485 | -0.759835(14) | 0.0149(7) |
| `tp0_L16_nngpeps` | NN-GPEPS (N_v = 4) | 16x16 | 0 | 5340 + 1500 | 10,144,053 | -0.760115(11) | 0.01287(24) |
| `tp0_L32_nngpeps` | NN-GPEPS (N_v = 3) | 32x32 | 0 | 1000 + 200 | 2,396,485 | -0.759163(5) | 0.01323(17) |
| `tpm02_L12_nngpeps` | NN-GPEPS (N_v = 3) | 12x12 | -0.2 | 2000 + 1000 | 2,396,485 | -0.745833(22) | 0.0290(10) |
| `tpm02_L16_nngpeps` | NN-GPEPS (N_v = 3) | 16x16 | -0.2 | 4972 + 500 | 2,396,485 | -0.746433(13) | 0.0201(5) |
| `tpm02_L24_nngpeps_init16` | NN-GPEPS (N_v = 3) | 24x24 | -0.2 | 958 + 416 | 2,396,485 | -0.746578(9) | 0.02033(31) |
| `tpm02_L24_nngpeps_init12` | NN-GPEPS (N_v = 3) | 24x24 | -0.2 | 1039 + 353 | 2,396,485 | -0.745005(11) | 0.03390(63) |
| `tpm02_L32_nngpeps` | NN-GPEPS (N_v = 3) | 32x32 | -0.2 | 502 + 160 | 2,396,485 | -0.746328(6) | 0.02053(18) |

- **Training steps:** unprojected + projected optimization steps on the final lattice. Except
  for the 16x16 backflows and the 16x4 NN-fPEPS, each state was warm-started from another lattice,
  as described in the SM.
- **E/N and sigma^2/N**: the projected values of
  SM Table S4, measured with 8192 samples per sweep.

## NN-GPEPS states

The `*_nngpeps*` states are the neural-network Gaussian PEPS of arXiv:2611.26604. They need the
`nngtn` package of [neural_gpeps](https://github.com/Chi-RZ/neural_gpeps) (Linux and an NVIDIA GPU; see its README).

Use the `Nv` and `delay_slots` listed in [nngpeps_states.json](nngpeps_states.json) for each state.
With `nngtn` installed, run the following from the repository root:

```python
import nngtn as ng

L, n = 24, 252                                     # N_up = N_dn = 7 L^2 / 16
ng.make_sites(L, L, (n, n))                        # the lattice comes first
model = ng.load_weights(ng.build_model(L, L, nv=3, delay_slots=64), "weights/tpm02_L24_nngpeps_init16.eqx")
state = ng.make_state(model, symm="flip0@flip1@spininverse")
spins = ng.load_chains("weights/tpm02_L24_nngpeps_init16_spins.npz")
psi = state(spins[:16])                            # psi.sign, psi.logabs
```

- `nv=4` for `tp0_L16_nngpeps`, `nv=3` for all others.
- `tpm02_L12_nngpeps` (`L, n = 12, 63`) is projected onto spin-inversion eigenvalue -1, which the
  `symm` string of `make_state` cannot express. Build its state directly:

  ```python
  import quantax as qtx
  from quantax.symmetry import Flip, SpinInverse

  symm = Flip(axis=0) @ Flip(axis=1) @ SpinInverse(eigval=-1)
  state = qtx.state.Variational(model, symm=symm, max_parallel=(2048, 256))
  ```

  All other states use eigenvalue +1, as in the example.
- The measurements of the paper use full float32 matrix products without TF32. To reproduce
  them, set `JAX_DEFAULT_MATMUL_PRECISION=highest`, or call
  `jax.config.update("jax_default_matmul_precision", "highest")` before the first array is created.
