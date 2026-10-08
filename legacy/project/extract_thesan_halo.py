import os
import numpy as np
import h5py
from thesan_offsets_utils import read_structure_particles


def silentremove(filename):
    try:
        os.remove(filename)
    except OSError as e:
        if e.errno != 2:
            raise


def extract_halo(simpath, snap=127, index_id=0, mode="subhalo", rmax_factor=2.0,
                 ptypes=[0, 1, 4, 5], out_dir=None, verbose=True):
    """
    Extract a single halo (or subhalo) region from THESAN snapshots into a compact HDF5 file.

    Parameters
    ----------
    simpath : str
        Simulation path (contains /output/)
    snap : int
        Snapshot number (e.g. 127)
    index_id : int
        Group ID (if mode="halo") or Subhalo ID (if mode="subhalo")
    mode : {"halo", "subhalo"}
        Extraction mode
    rmax_factor : float
        Extraction radius relative to R200
    ptypes : list[int]
        Particle types to include (default [0,1,4,5])
    out_dir : str
        Output directory (default: <simpath>/output/extractions)
    verbose : bool
        Print progress
    """

    if out_dir is None:
        out_dir = os.path.join(simpath, "output", "extractions")
    os.makedirs(out_dir, exist_ok=True)

    tag = "group" if mode == "halo" else "subhalo"
    outname = os.path.join(out_dir, f"snap_{snap:03d}_{tag}_{index_id}.hdf5")
    silentremove(outname)

    # Load basic info from snapshot header
    snap_base = os.path.join(simpath, f"output/snapdir_{snap:03d}")
    snapfile0 = os.path.join(snap_base, f"snap_{snap:03d}.0.hdf5")
    with h5py.File(snapfile0, "r") as f:
        header = dict(f["Header"].attrs)
        params = dict(f["Parameters"].attrs)
    a = header["Time"]; h = params["HubbleParam"]
    BoxSize = header["BoxSize"]; Redshift = header["Redshift"]

    if verbose:
        print(f"[Info] Extracting {mode} {index_id} at snapshot {snap}")
        print(f"[Info] a={a:.5f}, z={Redshift:.2f}, h={h:.3f}, Box={BoxSize:.1f}")

    # Load particles for each type
    particles = {}
    for ptype in ptypes:
        try:
            r, v, m = read_structure_particles(
                simpath, snap, index_id, ptype=ptype,
                rmax_factor=rmax_factor, mode=mode, verbose=(ptype == 0)
            )
            if len(r) > 0:
                particles[ptype] = (r, v, m)
        except Exception as e:
            print(f"[Warning] Failed to load PartType{ptype}: {e}")

    # Write output HDF5 in Arepo-style structure
    with h5py.File(outname, "w") as ef:
        g_header = ef.create_group("Header")
        for k, v in header.items():
            g_header.attrs[k] = v
        g_header.attrs["BoxSize"] = BoxSize
        g_header.attrs["NumPart_ThisFile"] = np.array(
            [len(particles[i][0]) if i in particles else 0 for i in range(6)],
            dtype=np.int64
        )
        g_header.attrs["rmax_factor"] = rmax_factor
        g_header.attrs["ExtractMode"] = mode
        g_header.attrs["IndexID"] = np.int64(index_id)

        g_params = ef.create_group("Parameters")
        for k, v in params.items():
            g_params.attrs[k] = v

        for ptype, (r, v, m) in particles.items():
            grp = ef.create_group(f"PartType{ptype}")
            grp.create_dataset("Coordinates", data=r)
            grp.create_dataset("Velocities", data=v)
            grp.create_dataset("Masses", data=m)

            grp["Coordinates"].attrs["Units"] = b"kpc"
            grp["Velocities"].attrs["Units"] = b"km/s"
            grp["Masses"].attrs["Units"] = b"Msun"

    if verbose:
        total = sum(len(x[0]) for x in particles.values())
        print(f"[OK] Saved {len(particles)} particle types ({total} total) to {outname}")

    return outname


# ==============================================================
# CLI Usage
# ==============================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Extract a halo/subhalo into compact Arepo-format HDF5.")
    parser.add_argument("simpath", help="Path to simulation directory (contains /output/)")
    parser.add_argument("snap", type=int, help="Snapshot number (e.g. 127)")
    parser.add_argument("index_id", type=int, help="Group or Subhalo index")
    parser.add_argument("--mode", type=str, default="subhalo", choices=["halo", "subhalo"],
                        help="Extraction mode: 'halo' or 'subhalo'")
    parser.add_argument("--rmax", type=float, default=2.0, help="rmax_factor (×R200)")
    parser.add_argument("--out", type=str, default=None, help="Output directory")
    args = parser.parse_args()

    extract_halo(args.simpath, snap=args.snap, index_id=args.index_id,
                 mode=args.mode, rmax_factor=args.rmax, out_dir=args.out)