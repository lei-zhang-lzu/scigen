# From-scratch SCIGEN mask core vs official DiffCSP code

## Mapping

| Paper (Alg. 1/2) | Official (`sample_scigen`) | Our `core_mask` |
|------------------|----------------------------|-----------------|
| \(M_t \leftarrow m\odot M^c_t+(1-m)\odot M^u_t\) | `mask_* * known + (1-mask_*) * unk` | `merge_masked` |
| \(q(M^c_{t-1}\mid M^c_0)\) for L,A | `C0 * L0 + C1 * rand` | `_forward_diffuse_gaussian` / inline |
| \(q(F^c_{t-1}\mid F^c_0)\) wrapped | `(x0 + sigma * rand) % 1` | same |
| DiffCSP corrector on F | Langevin step then merge | `scigen_sample_diffcsp` half-step |
| DiffCSP predictor on L,F,A | DDPM / score step then merge | predictor block |
| AL init (kagome, …) | `script/sc_utils.py` | `core_mask/lattices.py` |

## Official merge (excerpt)

```python
x_t_minus_1 = mask_x * x_t_minus_1_known + mask_x_inv * x_t_minus_1_unk
l_t_minus_1 = mask_l * l_t_minus_1_known + mask_l_inv * l_t_minus_1_unk
t_t_minus_1 = mask_t * t_t_minus_1_known + mask_t_inv * t_t_minus_1_unk
```

## What the toy decoder proves

With a near-zero noise decoder, Algorithm 2 still forces constrained sites
exactly onto \(M^c_0\) at \(t=0\), because the known branch is
\(q(\cdot_0\mid M^c_0)=M^c_0\). Unconstrained sites remain free.

## Next step for full paper reproduction

Replace the toy decoder with the pretrained DiffCSP CSPNet checkpoint
under `models/mp_20` and call official `gen_mul.py`, or wire the same
checkpoint into `scigen_sample_diffcsp`.
