from __future__ import print_function

import six
from os.path import isfile
from functools import lru_cache
import numpy as np
import h5py

def gcPath(basePath, snapNum, chunkNum=None):
    """
    THESAN-XL layout: single file, no chunks:
      <basePath>/fof_subhalo_tab_###.hdf5
    Keep chunkNum argument for API compatibility but ignore it.
    """
    filePath = f"{basePath}/fof_subhalo_tab_{snapNum:03d}.hdf5"
    if not isfile(filePath):
        raise FileNotFoundError(f"Group catalog not found: {filePath}")
    return filePath


def loadObjects(basePath, snapNum, gName, nName, fields):
    """ Load either halo or subhalo information from the group catalog. """
    result = {}

    # make sure fields is not a single element
    if isinstance(fields, six.string_types):
        fields = [fields]

    # Single file open (THESAN-XL single-file layout)
    with h5py.File(gcPath(basePath, snapNum), 'r') as f:

        result['count'] = f['Header'].attrs['N' + nName + '_Total']

        if not result['count']:
            print('warning: zero groups, empty return (snap=' + str(snapNum) + ').')
            return result

        # if fields not specified, load everything
        if not fields:
            fields = list(f[gName].keys())

        for field in fields:
            if field not in f[gName].keys():
                raise Exception("Group catalog does not have requested field [" + field + "]!")
            result[field] = f[gName][field][:]

    # only a single field? then return the array instead of a single item dict
    if len(fields) == 1:
        return result[fields[0]]

    return result


def loadSubhalos(basePath, snapNum, fields=None):
    """ Load all subhalo information from the entire group catalog for one snapshot
       (optionally restrict to a subset given by fields). """

    return loadObjects(basePath, snapNum, "Subhalo", "subgroups", fields)


def loadHalos(basePath, snapNum, fields=None):
    """ Load all halo information from the entire group catalog for one snapshot
       (optionally restrict to a subset given by fields). """

    return loadObjects(basePath, snapNum, "Group", "groups", fields)


@lru_cache(maxsize=64)
def loadHeader(basePath, snapNum):
    """ Load the group catalog header. Cached per (basePath, snapNum). """
    with h5py.File(gcPath(basePath, snapNum), 'r') as f:
        header = dict(f['Header'].attrs.items())

    return header


def load(basePath, snapNum):
    """ Load complete group catalog all at once. """
    r = {}
    r['subhalos'] = loadSubhalos(basePath, snapNum)
    r['halos']    = loadHalos(basePath, snapNum)
    r['header']   = loadHeader(basePath, snapNum)
    return r


@lru_cache(maxsize=4096)
def loadSingle(basePath, snapNum, haloID=-1, subhaloID=-1):
    """ Load all fields for one halo or subhalo. Cached; callers must not mutate result. """
    if (haloID < 0 and subhaloID < 0) or (haloID >= 0 and subhaloID >= 0):
        raise Exception("Must specify either haloID or subhaloID (and not both).")

    gName = "Subhalo" if subhaloID >= 0 else "Group"
    idx   = subhaloID if subhaloID >= 0 else haloID

    result = {}
    with h5py.File(gcPath(basePath, snapNum), 'r') as f:
        for haloProp in f[gName].keys():
            result[haloProp] = f[gName][haloProp][idx]
    return result

def gid_to_central_subid(basePath: str, snap: int, gid: int, *, verify: bool = True):
    gpath = f"{basePath}/fof_subhalo_tab_{snap:03d}.hdf5"

    with h5py.File(gpath, "r") as f:
        grp = f["Group"]
        sub = f["Subhalo"]

        if "GroupFirstSub" not in grp:
            raise KeyError(f"Missing Group/GroupFirstSub in {gpath}")

        first_sub = int(grp["GroupFirstSub"][int(gid)])
        nsubs = int(grp["GroupNsubs"][int(gid)]) if "GroupNsubs" in grp else None

        meta = {"gpath": gpath, "nsubs": nsubs}

        if verify and first_sub >= 0:
            if "SubhaloGroupNr" not in sub:
                raise KeyError(f"Missing Subhalo/SubhaloGroupNr in {gpath} (cannot verify)")
            gid_check = int(sub["SubhaloGroupNr"][first_sub])
            meta["gid_check"] = gid_check
            meta["ok"] = (gid_check == int(gid))

    return first_sub, meta