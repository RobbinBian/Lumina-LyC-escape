from .new_tipsysnap import TipsySnap
import numpy as np
from pynbody.array import SimArray

# ds_main - tipsysnap of the main galaxy
# boundary_correct - True, correct the position of partilces that are outside of the periodic boundary
du, vu, mu, rho_unit, sfr_unit  = 'kpc', 'km s^-1', 'Msol', 'Msol kpc**-3', 'Msol yr^-1'

# # crit - 40 Mpc by default
# def bound_c(data, cent_pos, boxsize, crit='halfbox'):
#     if crit == 'halfbox': crit = boxsize / 2.
#     print('The criterion of boundary:', crit)

#     delta_d = data - cent_pos 
#     dex_small, dex_large = np.where(delta_d <= -crit), np.where(delta_d >= crit)
#     if np.size(dex_large) > 0:
#         data[dex_large] = data[dex_large] - boxsize

#     if np.size(dex_small) > 0:
#         data[dex_small] = data[dex_small] + boxsize
#     return data

def bound_c(data, cent_pos, boxsize, crit='halfbox', *, label=None, verbose=False):
    """
    Periodic unwrap along ONE coordinate dimension.
    data: 1D array-like (e.g. all x of stars)
    cent_pos: scalar center (same unit as data)
    boxsize: scalar box size (same unit as data)
    crit: 'halfbox' or scalar threshold
    label: optional string for nicer logs (e.g. "stars.x")
    verbose: if True, prints summary when unwrap happens
    """
    if crit == 'halfbox':
        crit = boxsize / 2.0

    # compute offsets from center
    delta = data - cent_pos

    dex_large = np.where(delta >= crit)
    dex_small = np.where(delta <= -crit)

    n_large = int(np.size(dex_large[0]))
    n_small = int(np.size(dex_small[0]))
    n_tot   = int(np.size(data))
    n_shift = n_large + n_small

    # apply periodic shifts
    if n_large > 0:
        data[dex_large] = data[dex_large] - boxsize
    if n_small > 0:
        data[dex_small] = data[dex_small] + boxsize

    # only print if something actually moved (or if you explicitly want verbose always)
    if verbose and (n_shift > 0):
        tag = label if label is not None else "coord"
        frac = n_shift / n_tot if n_tot > 0 else 0.0

        # after unwrap, delta should be mostly within [-crit, crit]
        delta2 = data - cent_pos
        dmin = float(np.min(delta2)) if n_tot > 0 else np.nan
        dmax = float(np.max(delta2)) if n_tot > 0 else np.nan

        print(f"[boundary] {tag}: crit={crit:.6g}, shifted={n_shift}/{n_tot} ({frac:.3%}) "
              f"(+box={n_small}, -box={n_large}), delta_after=[{dmin:.6g},{dmax:.6g}]")

    return data

# def inip(pos_s, vel_s, mass_s, smoothlength=0.7, particleid=0, tform=0, pos_g=0, vel_g=0, rho_g=0, mass_g=0, metals_s=0, metals_g=0, pos_dm=0, vel_dm=0, mass_dm=0, boundary_correct=True, cent_pos=None, boxsize=None, use_metals=False):

#     nm_star, nm_gas, nm_dm = int(np.size(pos_s)/3), int(np.size(pos_g)/3), int(np.size(pos_dm)/3)
#     print("Gas:", nm_gas, "DM:", nm_dm, "Stars:", nm_star)
#     print('smoothlength:', smoothlength)

#     # Generate a new tipsysnap that is large enough.
#     # Initially, the new tipsysnap gives zeros. 
#     TS = TipsySnap(nm_star, nm_dm, nm_gas, 3)
#     newTS = TS.newtipsy()

#     # Collect the datasets recorded in the tipsy file.
# #   for ik in ds_dwarf.dm.keys(): 
# #       if ik not in keys: keys.append(ik)
#     if np.size(mass_s) == 1: 
#         mass_s = np.ones(nm_star) * mass_s
        
#     if nm_star > 1:  
#         newTS.star['x'], newTS.star['y'], newTS.star['z'] = SimArray(pos_s[0], du), SimArray(pos_s[1], du), SimArray(pos_s[2], du)
#         if boundary_correct: 
#             for ipos, data in enumerate([newTS.star['x'], newTS.star['y'], newTS.star['z']]):
#                 data = bound_c(data, cent_pos=cent_pos[ipos], boxsize=boxsize)

#         newTS.star['vx'], newTS.star['vy'], newTS.star['vz'] = SimArray(vel_s[0], vu), SimArray(vel_s[1], vu), SimArray(vel_s[2], vu)
#         newTS.star['mass'] = SimArray(mass_s, mu)
#         newTS.star['eps'] = SimArray(np.ones(np.size(mass_s)) * smoothlength, 'kpc')
#         newTS.star['iord'] = SimArray(particleid)
#         newTS.star['tform'] = SimArray(tform)
#         if use_metals:
#             print('metals_s', metals_s)
#             newTS.star['metals'] = SimArray(metals_s)

#     if nm_gas > 1:  
#         newTS.gas['x'], newTS.gas['y'], newTS.gas['z'] = SimArray(pos_g[0], du), SimArray(pos_g[1], du), SimArray(pos_g[2], du)
#         if boundary_correct: 
#             for ipos, data in enumerate([newTS.gas['x'], newTS.gas['y'], newTS.gas['z']]):
#                 data = bound_c(data, cent_pos=cent_pos[ipos], boxsize=boxsize)

#         newTS.gas['vx'], newTS.gas['vy'], newTS.gas['vz'] = SimArray(vel_g[0], vu), SimArray(vel_g[1], vu), SimArray(vel_g[2], vu)
#         newTS.gas['mass'] = SimArray(mass_g, mu)
#         newTS.gas['rho'] = SimArray(rho_g, rho_unit)
#         if use_metals:
#             newTS.gas['metals'] = SimArray(metals_g)

#     if nm_dm > 1:  
#         newTS.dm['x'], newTS.dm['y'], newTS.dm['z'] = SimArray(pos_dm[0], du), SimArray(pos_dm[1], du), SimArray(pos_dm[2], du)
#         if boundary_correct: 
#             for ipos, data in enumerate([newTS.dm['x'], newTS.dm['y'], newTS.dm['z']]):
#                 data = bound_c(data, cent_pos=cent_pos[ipos], boxsize=boxsize)

#         newTS.dm['vx'], newTS.dm['vy'], newTS.dm['vz'] = SimArray(vel_dm[0], vu), SimArray(vel_dm[1], vu), SimArray(vel_dm[2], vu)
#         newTS.dm['mass'] = SimArray(mass_dm, mu)

#     return newTS

def inip(
    pos_s, vel_s, mass_s,
    smoothlength=0.7, particleid=0, tform=0,
    pos_g=0, vel_g=0, rho_g=0, mass_g=0, sfr_g=0,
    metals_s=0, metals_g=0,
    pos_dm=0, vel_dm=0, mass_dm=0,
    boundary_correct=True, cent_pos=None, boxsize=None,
    use_metals=False,
    boundary_verbose=False
):
    nm_star, nm_gas, nm_dm = int(np.size(pos_s)/3), int(np.size(pos_g)/3), int(np.size(pos_dm)/3)

    print(f"Particles: Stars={nm_star}  Gas={nm_gas}  DM={nm_dm}")
    print(f"smoothlength = {smoothlength:.6g} kpc")
    if boundary_correct:
        print(f"boundary_correct=True  boxsize={float(boxsize):.6g} kpc  center={cent_pos}")

    TS = TipsySnap(nm_star, nm_dm, nm_gas, 3)
    newTS = TS.newtipsy()

    if np.size(mass_s) == 1:
        mass_s = np.ones(nm_star) * mass_s

    # ---------------- stars ----------------
    if nm_star > 1:
        newTS.star['x'] = SimArray(pos_s[0], du)
        newTS.star['y'] = SimArray(pos_s[1], du)
        newTS.star['z'] = SimArray(pos_s[2], du)

        if boundary_correct:
            newTS.star['x'] = bound_c(newTS.star['x'], cent_pos=cent_pos[0], boxsize=boxsize, label="stars.x", verbose=boundary_verbose)
            newTS.star['y'] = bound_c(newTS.star['y'], cent_pos=cent_pos[1], boxsize=boxsize, label="stars.y", verbose=boundary_verbose)
            newTS.star['z'] = bound_c(newTS.star['z'], cent_pos=cent_pos[2], boxsize=boxsize, label="stars.z", verbose=boundary_verbose)

        newTS.star['vx'] = SimArray(vel_s[0], vu)
        newTS.star['vy'] = SimArray(vel_s[1], vu)
        newTS.star['vz'] = SimArray(vel_s[2], vu)

        newTS.star['mass'] = SimArray(mass_s, mu)
        newTS.star['eps']  = SimArray(np.ones(np.size(mass_s)) * smoothlength, 'kpc')
        newTS.star['iord'] = SimArray(particleid)
        newTS.star['tform']= SimArray(tform)

        if use_metals:
            newTS.star['metals'] = SimArray(metals_s)

    # ---------------- gas ----------------
    if nm_gas > 1:
        newTS.gas['x'] = SimArray(pos_g[0], du)
        newTS.gas['y'] = SimArray(pos_g[1], du)
        newTS.gas['z'] = SimArray(pos_g[2], du)

        if boundary_correct:
            newTS.gas['x'] = bound_c(newTS.gas['x'], cent_pos=cent_pos[0], boxsize=boxsize, label="gas.x", verbose=boundary_verbose)
            newTS.gas['y'] = bound_c(newTS.gas['y'], cent_pos=cent_pos[1], boxsize=boxsize, label="gas.y", verbose=boundary_verbose)
            newTS.gas['z'] = bound_c(newTS.gas['z'], cent_pos=cent_pos[2], boxsize=boxsize, label="gas.z", verbose=boundary_verbose)

        newTS.gas['vx'] = SimArray(vel_g[0], vu)
        newTS.gas['vy'] = SimArray(vel_g[1], vu)
        newTS.gas['vz'] = SimArray(vel_g[2], vu)

        newTS.gas['mass'] = SimArray(mass_g, mu)
        newTS.gas['rho']  = SimArray(rho_g, rho_unit)
        newTS.gas['sfr'] = SimArray(sfr_g, sfr_unit)

        if use_metals:
            newTS.gas['metals'] = SimArray(metals_g)

    # ---------------- dm ----------------
    if nm_dm > 1:
        newTS.dm['x'] = SimArray(pos_dm[0], du)
        newTS.dm['y'] = SimArray(pos_dm[1], du)
        newTS.dm['z'] = SimArray(pos_dm[2], du)

        if boundary_correct:
            newTS.dm['x'] = bound_c(newTS.dm['x'], cent_pos=cent_pos[0], boxsize=boxsize, label="dm.x", verbose=boundary_verbose)
            newTS.dm['y'] = bound_c(newTS.dm['y'], cent_pos=cent_pos[1], boxsize=boxsize, label="dm.y", verbose=boundary_verbose)
            newTS.dm['z'] = bound_c(newTS.dm['z'], cent_pos=cent_pos[2], boxsize=boxsize, label="dm.z", verbose=boundary_verbose)

        newTS.dm['vx'] = SimArray(vel_dm[0], vu)
        newTS.dm['vy'] = SimArray(vel_dm[1], vu)
        newTS.dm['vz'] = SimArray(vel_dm[2], vu)

        newTS.dm['mass'] = SimArray(mass_dm, mu)

    return newTS