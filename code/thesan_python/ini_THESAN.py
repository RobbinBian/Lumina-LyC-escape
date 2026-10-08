import thesan_python as ts
import numpy as np
from astropy.cosmology import LambdaCDM
import astropy.units as u

Snapshot = 121
BasePath="/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/100cMpc"

# =============================================================================
# Physical constants (CGS)
# =============================================================================
KPC_IN_CM = 3.0856775814671916e21
KM_IN_CM = 1.0e5
MSUN_IN_G = 1.98847e33
M_PROTON_G = 1.67262192369e-24
HYDROGEN_MASSFRAC_DEFAULT = 0.76

# =============================================================================
# Simulation units
# =============================================================================
grav_const = 4.30091e-6   # For galaxy unit Msun/
H0 = 67.660000 # km/s/Mpc
Munit = 1e10    # Msun/h

# The cosmological parameters of THESAN
# Planck 2020
OmegaM = 0.26066676
OmegaB = 0.04897468
OmegaL = 0.6902672
sigma8 = 0.810226
h0 = 0.6766

def units(Snapshot, run=None):
    Header = ts.groupcat.loadHeader(BasePath, Snapshot)  # 你现在能跑通就保持不动
    h = float(Header["HubbleParam"])
    z = float(Header["Redshift"])
    a = 1.0 / (1.0 + z)

    Munith = Munit / h      # (1e10 Msun/h) -> Msun
    lunith = a / h          # (ckpc/h) -> physical kpc
    vunith = np.sqrt(a)     # Velocities -> peculiar km/s
    BoxSize = float(Header["BoxSize"]) * lunith  # physical kpc

    # THESAN-XL 的 stellar softening：你表里 Type4 = 1.2 (kpc)
    softr = 1.2  # kpc (physical)

    if run is None:
        return Munith, lunith, vunith
    else:
        return Munith, lunith, vunith, softr

def _a_dot(a, h0, om_m, om_l):
    om_k = 1.0 - om_m - om_l
    return h0 * a * np.sqrt(om_m * (a ** -3) + om_k * (a ** -2) + om_l)

def _a_dot_recip(*args):
    return 1. / _a_dot(*args)

# H0 = 100*h0 km/s/Mpc
cosmo = LambdaCDM(H0=(100.0*h0) * u.km/u.s/u.Mpc, Om0=OmegaM, Ode0=OmegaL, Ob0=OmegaB)

def z_from_a(a):
    a = np.asarray(a, dtype=float)
    return 1.0/a - 1.0

def a_from_z(z):
    z = np.asarray(z, dtype=float)
    return 1.0/(1.0+z)

# 宇宙年龄 t(z) [Gyr]
def FT(z):
    z = np.asarray(z, dtype=float)
    return cosmo.age(z).value  # Gyr

# 给定 z（或给定 a），算“现在(默认z=0)的恒星年龄”= t(0)-t(z_form)
def age(z_or_a, *, data_scalefactor=False, z_now=0.0):
    x = np.asarray(z_or_a, dtype=float)
    z_form = z_from_a(x) if data_scalefactor else x
    return FT(z_now) - FT(z_form)  # Gyr

def redshift_snapshot(snaps, return_opt=None):
    snaps = np.atleast_1d(snaps).astype(int)
    z = np.zeros_like(snaps, dtype=float)

    for i, s in enumerate(snaps):
        hdr = ts.groupcat.loadHeader(BasePath, int(s))
        z[i] = float(hdr["Redshift"])

    if return_opt is None:
        return z[0] if z.size == 1 else z
    if return_opt == "FT":
        out = FT(z)
    elif return_opt == "age":
        out = age(z, data_scalefactor=False)  # t(0)-t(z)
    else:
        raise ValueError("return_opt must be None|'FT'|'age'")

    return float(out) if np.size(out) == 1 else out


def stellar_age_Gyr(a_now, a_form):
    """
    Calculate stellar age in Gyr given current and formation scale factors.

    Parameters
    ----------
    a_now : float
        Current scale factor
    a_form : array_like
        Formation scale factor(s) of stars (must be > 0 for real stars)

    Returns
    -------
    age : ndarray
        Stellar age in Gyr
    """
    a_form = np.asarray(a_form, dtype=float)
    z_form = z_from_a(a_form)
    z_now = z_from_a(a_now)
    return np.maximum(0.0, FT(z_now) - FT(z_form))