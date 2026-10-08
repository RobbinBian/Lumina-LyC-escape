import numpy as np
import h5py, os, errno

# ---------- Constants ----------
c = 2.99792458e10
kB = 1.380648813e-16
hP = 6.626069573e-27
mH = 1.6735327e-24
Msun = 1.988435e33
pc = 3.085677581467192e18
kpc = 1e3 * pc
Mpc = 1e6 * pc
km = 1e5
yr = 365.24 * 86400.
Myr = 1e6 * yr
HYDROGEN_MASSFRAC = 0.76
HE_ABUND = (1. / HYDROGEN_MASSFRAC - 1.) / 4.
HUBBLE = 3.2407789e-18
SEC_PER_GIGAYEAR = 3.15576e16


def silentremove(filename):
    try:
        os.remove(filename)
    except OSError as e:
        if e.errno != errno.ENOENT:
            raise


def arepo_to_colt(snap=127, group=0, out_dir='.', verbose=True):
    os.makedirs(f"{out_dir}/colt/ics", exist_ok=True)
    arepo_filename = f"{out_dir}/extractions/snap_{snap:03d}_subhalo_{group}.hdf5"
    colt_filename = f"{out_dir}/colt/ics/colt_{snap:03d}.hdf5"
    silentremove(colt_filename)

    if not os.path.isfile(arepo_filename):
        print(f"[Error] File not found: {arepo_filename}")
        return

    with h5py.File(arepo_filename, 'r') as f, h5py.File(colt_filename, 'w') as ef:
        # Header info
        hhead = f['Header']
        a = hhead.attrs['Time']
        z = hhead.attrs.get('Redshift', 1/a - 1)
        BoxSize = hhead.attrs['BoxSize']

        # Parameters
        p = f['Parameters']
        h = p.attrs['HubbleParam']
        Omega0 = p.attrs['Omega0']
        OmegaB = p.attrs['OmegaBaryon']
        UnitLength_in_cm = p.attrs['UnitLength_in_cm']
        UnitMass_in_g = p.attrs['UnitMass_in_g']
        UnitVelocity_in_cm_per_s = p.attrs['UnitVelocity_in_cm_per_s']

        # Conversion factors
        length_to_cgs = a * UnitLength_in_cm / h
        mass_to_cgs = UnitMass_in_g / h
        mass_to_Msun = mass_to_cgs / Msun
        velocity_to_cgs = np.sqrt(a) * UnitVelocity_in_cm_per_s
        volume_to_cgs = length_to_cgs**3
        density_to_cgs = mass_to_cgs / volume_to_cgs

        # ----- Gas -----
        gas = f['PartType0']
        r = gas['Coordinates'][:].astype(np.float64)
        v = gas['Velocities'][:].astype(np.float64)
        m = gas['Masses'][:].astype(np.float64)
        n_cells = len(r)

        # ----- Stars -----
        stars_flag = 'PartType4' in f.keys()
        if stars_flag:
            stars = f['PartType4']
            r_star = stars['Coordinates'][:].astype(np.float64)
            v_star = stars['Velocities'][:].astype(np.float64)
            m_star = stars['Masses'][:].astype(np.float64)
            n_stars = len(r_star)
        else:
            n_stars = 0

        # Convert to CGS
        r *= length_to_cgs
        v *= velocity_to_cgs
        m *= mass_to_cgs
        if stars_flag:
            r_star *= length_to_cgs
            v_star *= velocity_to_cgs
            m_star *= mass_to_cgs

        if verbose:
            print(f"[Info] a={a:.5f}, h={h:.3f}, Box={BoxSize:.1f} ckpc/h, z={z:.2f}")
            print(f"[Info] Gas N={n_cells}, Stars N={n_stars}")

        # ----- Write output -----
        ef.attrs['n_cells'] = n_cells
        ef.attrs['n_stars'] = n_stars
        ef.attrs['redshift'] = z
        ef.attrs['Omega0'] = Omega0
        ef.attrs['OmegaB'] = OmegaB
        ef.attrs['h100'] = h

        ef.create_dataset('r', data=r); ef['r'].attrs['units'] = b'cm'
        ef.create_dataset('v', data=v); ef['v'].attrs['units'] = b'cm/s'
        ef.create_dataset('rho', data=density_to_cgs * m); ef['rho'].attrs['units'] = b'g/cm^3'
        ef.create_dataset('id', data=np.arange(n_cells, dtype=np.int64))

        if stars_flag:
            ef.create_dataset('r_star', data=r_star); ef['r_star'].attrs['units'] = b'cm'
            ef.create_dataset('v_star', data=v_star); ef['v_star'].attrs['units'] = b'cm/s'
            ef.create_dataset('m_star', data=m_star / Msun); ef['m_star'].attrs['units'] = b'Msun'
            ef.create_dataset('id_star', data=np.arange(n_stars, dtype=np.int64))

        print(f"[Done] Wrote COLT IC file: {colt_filename}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 3:
        snap, out_dir = int(sys.argv[1]), sys.argv[2]
    else:
        raise ValueError("Usage: python arepo_to_colt_xl.py snap out_dir")
    arepo_to_colt(snap=snap, out_dir=out_dir)