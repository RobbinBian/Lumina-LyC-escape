# Catalog Format

This describes the current internal `catalogs_newgc` inputs; check the public release schema before publishing. Generation and analysis-use instructions are in [newgc_workflow.md](newgc_workflow.md).

Use the complete-snapshot newgc products. The former blanket exclusion of snapshots 074, 102, 106, and 111 based on old incomplete inputs is superseded; apply field/aperture selections appropriate to the analysis.

## Membership

The snapshot catalogs have paired `dustfree` and `dtm` configurations. A root-level `gid` identifies a FoF group within a snapshot, not a persistent cross-snapshot object. Scalar halo datasets share its row order. Spectral and angular arrays follow `massive_gid` and must be joined by ID. The `outside_only` group has separate IDs for hosts without an internal RT source.

## Native Fields

| Field | Definition and native units |
| --- | --- |
| `M_200`, `R_200` | Critical-overdensity mass and comoving radius, in 10^10 h^-1 solar masses and h^-1 ckpc. |
| `M_stars`, `M_gas` | FoF stellar and gas masses, in 10^10 h^-1 solar masses. The manuscript's stellar-mass versus halo-mass relation separately uses stellar mass within R200. |
| `SFR_200` | FoF-group SFR inherited from `GroupSFR`, in solar masses per year, despite the legacy field name. |
| `Ndot_int`, `Ndot_outside` | Intrinsic stellar photon rates inside and outside R200, in s^-1. |
| `f_esc` | Internal-source resolved transmission, without the ISM factor 0.18. |
| `f_HI`, `f_HeI`, `f_HeII`, `f_abs` | Resolved absorption fractions of internal-source photons; `f_abs` is dust absorption. |
| `bin_edges_eV` | The 32 energy edges defining 31 spectral bins. |
| `bin_Ndot`, `bin_f_esc` | Intrinsic rate per energy bin in s^-1 and resolved transmission, ordered by `massive_gid`. |
| `map`, `mu` | Resolved transmission on 1200 HEALPix directions and in 100 signed-mu bins. |
| `L_hat`, `L_flag` | Adopted angular-momentum axis and its reliability flag. |
| `stars/gid`, `stars/offset` | IDs and offsets into flattened stellar arrays; block i occupies the half-open range `[offset[i], offset[i+1])`. |
| `stars/Ndot_int`, `stars/age_star` | Per-star intrinsic photon rate in s^-1 and age in Gyr. |

## Photon Normalization

For native values `I = Ndot_int`, `O = Ndot_outside`, and `T = f_esc`, the analysis constructs `Ndot_int_total = I + O` and `Ndot_esc_total = 0.18 * (I*T + O)`. Outer-only hosts contribute `I = 0`. The legacy native `Ndot_esc_corr` instead combines `I*T + 0.18*O`; it is not the total escaped rate used for internal-source hosts. Spectral and map analyses multiply native transmission by 0.18 and omit outer sources.

## Legacy Stellar Encoding

The flattened `stars/Ndot_esc` input contains both absolute rates and fractions of a halo's intrinsic photon rate. Sum the intrinsic and stored escaped entries in each stellar block as `S_I` and `S_E`. A positive block with `S_I > 1e20` s^-1 and numerical ratio `S_E/S_I < 1e-20` is treated as fractional storage and multiplied by `S_I`; absolute-rate blocks are unchanged. Zero blocks remain zero, and invalid entries are flagged. Check the recovered sum against the independently stored halo product `I*T` before using escaped stellar weights. Halo-budget figures use scalar fields and do not depend on this stellar encoding.
