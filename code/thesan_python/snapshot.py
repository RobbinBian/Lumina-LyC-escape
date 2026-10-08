from __future__ import print_function

import numpy as np
import h5py
import six
from functools import lru_cache
from os.path import isfile
from .util import partTypeNum
from .groupcat import gcPath

def snapPath(basePath, snapNum, chunkNum=None):
    """
    THESAN-XL layout: single file, no chunks:
      <basePath>/snap_###.hdf5
    """
    filePath = f"{basePath}/snap_{snapNum:03d}.hdf5"
    if not isfile(filePath):
        raise FileNotFoundError(f"Snapshot not found: {filePath}")
    return filePath


def getNumPart(header):
    """ Calculate number of particles of all types given a snapshot header. """
    nTypes = 6

    nPart = np.zeros(nTypes, dtype=np.int64)
    for j in range(nTypes):
        nPart[j] = header['NumPart_Total'][j] | (header['NumPart_Total_HighWord'][j] << 32)

    return nPart


@lru_cache(maxsize=64)
def _snap_scalars_cached(basePath, snapNum):
    """
    Cache per-snapshot scalars used for IntCoordinates -> physical kpc conversion.
    Returns: (a_over_h, int_scale)
    """
    sp = snapPath(basePath, snapNum)
    with h5py.File(sp, "r") as f:
        box_comov = float(f["Header"].attrs["BoxSize"])  # ckpc/h (only for fallback)
        a         = float(f["Header"].attrs["Time"])
        h         = float(f["Parameters"].attrs["HubbleParam"])
        a_over_h  = a / h
        int_scale = float(f["Header"].attrs.get("IntToCoordFactor", box_comov / (2**32)))
    return float(a_over_h), float(int_scale)


def _split_field_path(basePath, snapNum, ptNum, field):
    """Path for split-field storage: basePath/PartType{N}/{field}_{snap:03d}.hdf5"""
    return f"{basePath}/PartType{ptNum}/{field}_{snapNum:03d}.hdf5"


@lru_cache(maxsize=16)
def _has_split_fields(basePath, snapNum, ptNum):
    """Return True if split-field storage exists for this particle type."""
    return isfile(_split_field_path(basePath, snapNum, ptNum, "IntCoordinates"))


def loadSubset(basePath, snapNum, partType, fields=None, subset=None, mdi=None, sq=True):
    """
    THESAN single-file snapshot reader (FAST PATH).
    - No Coordinates dataset assumed to exist.
    - Always use IntCoordinates, convert to physical kpc, returned as result["Coordinates"].
    - If user requests 'Coordinates' or 'IntCoordinates' in fields, we satisfy it via IntCoordinates conversion.
    - Falls back to split-field storage (basePath/PartType{N}/{field}_{snap:03d}.hdf5) when
      the main snap file does not contain the requested particle type (e.g. 500cMpc_new_subfind
      stores PartType0 as separate per-field HDF5 files).
    """

    result = {}
    ptNum = partTypeNum(partType)
    gName = "PartType" + str(ptNum)

    if isinstance(fields, six.string_types):
        fields = [fields]

    # -------------------------
    # determine slice (start,count)
    # -------------------------
    if subset is None:
        raise ValueError("loadSubset requires subset (lenType/offsetType).")
    start = int(subset["offsetType"][ptNum])
    count = int(subset["lenType"][ptNum])

    result["count"] = count
    if count <= 0:
        if sq and fields and len(fields) == 1:
            if fields[0] in ("Coordinates", "IntCoordinates"):
                return np.zeros((0, 3), dtype=np.float64)
            return np.zeros((0,), dtype=np.float64)
        return result

    # -------------------------
    # load + convert coords
    # -------------------------
    a_over_h, int_scale = _snap_scalars_cached(basePath, snapNum)
    slc = slice(start, start + count)

    with h5py.File(snapPath(basePath, snapNum), "r") as f:
        use_split = gName not in f

    if use_split:
        # Split-field fallback: each field lives in basePath/PartType{N}/{field}_{snap:03d}.hdf5
        if not _has_split_fields(basePath, snapNum, ptNum):
            raise Exception(f"object '{gName}' doesn't exist in snap and no split-field files found")

        if not fields:
            raise ValueError("loadSubset split-field path requires explicit fields list")

        need_coords = any(ff in ("Coordinates", "IntCoordinates") for ff in fields)
        if need_coords:
            coord_path = _split_field_path(basePath, snapNum, ptNum, "IntCoordinates")
            with h5py.File(coord_path, "r") as f:
                coords = f["IntCoordinates"][slc].astype(np.float64) * (int_scale * a_over_h)
            result["Coordinates"] = coords

        for i, field in enumerate(fields):
            if field in ("Coordinates", "IntCoordinates"):
                continue
            field_path = _split_field_path(basePath, snapNum, ptNum, field)
            if not isfile(field_path):
                raise Exception(f"Particle type [{ptNum}] split field [{field}] not found: {field_path}")
            with h5py.File(field_path, "r") as f:
                if mdi is None or mdi[i] is None:
                    result[field] = f[field][slc]
                else:
                    result[field] = f[field][slc, mdi[i]]

    else:
        with h5py.File(snapPath(basePath, snapNum), "r") as f:
            g = f[gName]

            if not fields:
                # 默认读所有字段，但我们仍然会额外生成 result["Coordinates"]
                fields = list(g.keys())

            # 如果用户需要坐标（写 Coordinates 或 IntCoordinates），我们只读 IntCoordinates 一次
            need_coords = any(ff in ("Coordinates", "IntCoordinates") for ff in fields)

            if need_coords:
                # 只用 IntCoordinates：整数坐标 -> ckpc/h -> physical kpc
                # (IntToCoordFactor) gives ckpc/h; then * (a/h)
                coords = g["IntCoordinates"][slc].astype(np.float64) * (int_scale * a_over_h)
                result["Coordinates"] = coords  # 统一输出 key

            for i, field in enumerate(fields):
                if field in ("Coordinates", "IntCoordinates"):
                    continue

                if field not in g:
                    raise Exception(f"Particle type [{ptNum}] does not have field [{field}]")

                if mdi is None or mdi[i] is None:
                    result[field] = g[field][slc]
                else:
                    result[field] = g[field][slc, mdi[i]]

    # -------------------------
    # sq behavior
    # -------------------------
    if sq and fields and len(fields) == 1:
        if fields[0] in ("Coordinates", "IntCoordinates"):
            return result["Coordinates"]
        return result[fields[0]]

    return result


@lru_cache(maxsize=4096)
def getSnapOffsets(basePath, snapNum, id, type):
    """
    THESAN single-file layout: offsets live directly in the group catalog datasets:
      Group/GroupLenType, Group/GroupOffsetType
      Subhalo/SubhaloLenType, Subhalo/SubhaloOffsetType

    Returns a dict compatible with old call sites:
      r['lenType']    : (6,)
      r['offsetType'] : (6,)

    Result is cached per (basePath, snapNum, id, type) so that gas and star
    loadHalo calls for the same halo share one gc file open.
    """

    gid = int(id)
    with h5py.File(gcPath(basePath, snapNum), "r") as f:
        if type == "Group":
            r_len = f["Group/GroupLenType"][gid, :]
            r_off = f["Group/GroupOffsetType"][gid, :]
        elif type == "Subhalo":
            r_len = f["Subhalo/SubhaloLenType"][gid, :]
            r_off = f["Subhalo/SubhaloOffsetType"][gid, :]
        else:
            raise ValueError("type must be 'Group' or 'Subhalo'")

    return {"lenType": r_len, "offsetType": r_off}


def loadSubhalo(basePath, snapNum, id, partType, fields=None):
    """ Load all particles/cells of one type for a specific subhalo
        (optionally restricted to a subset fields). """
    # load subhalo length, compute offset, call loadSubset
    subset = getSnapOffsets(basePath, snapNum, id, "Subhalo")
    return loadSubset(basePath, snapNum, partType, fields, subset=subset)


def loadHalo(basePath, snapNum, id, partType, fields=None):
    """ Load all particles/cells of one type for a specific halo
        (optionally restricted to a subset fields). """
    # load halo length, compute offset, call loadSubset
    subset = getSnapOffsets(basePath, snapNum, id, "Group")
    return loadSubset(basePath, snapNum, partType, fields, subset=subset)


# =============================================================================
# SnapReader: Persistent HDF5 file handles for batch processing
# =============================================================================

class SnapReader:
    """
    Persistent HDF5 reader that keeps snapshot + FOF files open across halos.

    Use this when processing many halos from the same snapshot to avoid the
    overhead of repeatedly opening/closing HDF5 files (~0.05-0.1s per open).

    NOT thread-safe: create one SnapReader per thread.

    Usage:
        with SnapReader(basePath, snapNum) as reader:
            for gid in gid_list:
                data = reader.load_halo_fields(gid, "gas", fields)
    """

    def __init__(self, basePath, snapNum):
        self.basePath = basePath
        self.snapNum = snapNum
        self.snap_fh = h5py.File(snapPath(basePath, snapNum), 'r')
        self.gc_fh = h5py.File(gcPath(basePath, snapNum), 'r')
        self.a_over_h, self.int_scale = _snap_scalars_cached(basePath, snapNum)

    def close(self):
        """Close all open file handles."""
        self.snap_fh.close()
        self.gc_fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def get_offsets(self, gid, type="Group"):
        """
        Get particle offsets and lengths for a halo/subhalo.
        Like getSnapOffsets but uses pre-opened gc file handle.
        """
        prefix = type
        lenType = self.gc_fh[f"{prefix}/{prefix}LenType"][gid, :]
        offsetType = self.gc_fh[f"{prefix}/{prefix}OffsetType"][gid, :]
        return {"lenType": lenType, "offsetType": offsetType}

    def load_halo_fields(self, gid, partType, fields, type="Group"):
        """
        Load particle fields for a halo using pre-opened file handles.
        Like loadHalo but avoids file open/close per call.

        Falls back to split-field storage when the snap file does not
        contain the requested particle type (e.g. 500cMpc_new_subfind).

        Parameters
        ----------
        gid : int
            Halo or subhalo ID
        partType : str
            Particle type name ("gas", "stars", etc.)
        fields : list of str
            Field names to load
        type : str
            "Group" or "Subhalo"

        Returns
        -------
        dict with loaded fields + "count" key
        """
        subset = self.get_offsets(gid, type)
        ptNum = partTypeNum(partType)
        gName = f"PartType{ptNum}"
        start = int(subset["offsetType"][ptNum])
        count = int(subset["lenType"][ptNum])

        result = {"count": count}
        if count <= 0:
            return result

        slc = slice(start, start + count)

        if gName in self.snap_fh:
            # Normal path: particle type in main snap file
            g = self.snap_fh[gName]

            need_coords = any(f in ("Coordinates", "IntCoordinates") for f in fields)
            if need_coords:
                coords = g["IntCoordinates"][slc].astype(np.float64) * (
                    self.int_scale * self.a_over_h
                )
                result["Coordinates"] = coords

            for field in fields:
                if field in ("Coordinates", "IntCoordinates"):
                    continue
                if field not in g:
                    raise KeyError(f"PartType{ptNum} does not have field '{field}'")
                result[field] = g[field][slc]

        else:
            # Split-field fallback: basePath/PartType{N}/{field}_{snap:03d}.hdf5
            if not _has_split_fields(self.basePath, self.snapNum, ptNum):
                raise KeyError(
                    f"'{gName}' not in snap and no split-field files found in {self.basePath}"
                )

            need_coords = any(f in ("Coordinates", "IntCoordinates") for f in fields)
            if need_coords:
                coord_path = _split_field_path(self.basePath, self.snapNum, ptNum, "IntCoordinates")
                with h5py.File(coord_path, "r") as fh:
                    coords = fh["IntCoordinates"][slc].astype(np.float64) * (
                        self.int_scale * self.a_over_h
                    )
                result["Coordinates"] = coords

            for field in fields:
                if field in ("Coordinates", "IntCoordinates"):
                    continue
                field_path = _split_field_path(self.basePath, self.snapNum, ptNum, field)
                if not isfile(field_path):
                    raise KeyError(
                        f"PartType{ptNum} split field '{field}' not found: {field_path}"
                    )
                with h5py.File(field_path, "r") as fh:
                    result[field] = fh[field][slc]

        return result

    def get_halo_center_and_r200(self, gid, cosmo):
        """
        Read GroupPos + Group_R_Crit200 from pre-opened FOF catalog.

        Parameters
        ----------
        gid : int
            Group ID
        cosmo : dict
            Cosmology dict from _get_cosmology_and_units

        Returns
        -------
        center_phys_kpc : ndarray (3,)
        r200_phys_kpc : float
        """
        a, h = cosmo["a"], cosmo["h"]
        box_code = cosmo["box_code"]
        pos_code = self.gc_fh["Group/GroupPos"][gid]
        r200_code = self.gc_fh["Group/Group_R_Crit200"][gid]
        center_phys_kpc = (pos_code % box_code) * (a / h)
        r200_phys_kpc = float(r200_code * (a / h))
        return center_phys_kpc, r200_phys_kpc