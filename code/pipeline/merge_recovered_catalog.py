#!/usr/bin/env python3
"""Build and validate a recovered catalogue without changing its source.

The recovered input must already contain every science field present in the
original catalogue. Publication is a separate, explicitly requested operation.
No science values are inferred, filled, or recomputed by this tool.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

import h5py
import numpy as np
try:
    import hdf5plugin  # noqa: F401
except ImportError:
    pass

MASSIVE_NAMES = {
    "bin_L", "bin_Ndot", "bin_f_esc", "bin_f_abs", "bin_f_src", "bin_l_abs",
    "bin_f_esc_corr", "bin_Ndot_outside", "radial_avg", "map", "mu", "mu2",
    "f_esc_HI_corr", "f_esc_HeI_corr", "f_esc_HeII_corr",
}
KEYS = {"gid", "massive_gid", "bin_edges_eV"}
CHUNK_BYTES = 32 * 1024**2


def file_state(path):
    st = Path(path).stat()
    return {"path": str(Path(path).resolve()), "size": st.st_size,
            "mtime_ns": st.st_mtime_ns, "inode": st.st_ino, "device": st.st_dev}


def same_file_state(a, b):
    # Linux device numbers are local to each cluster node, not persistent IDs.
    return all(a[k] == b[k] for k in ('path', 'size', 'mtime_ns', 'inode'))


def _digest_values(a, digest):
    a = np.asarray(a)
    if a.dtype.hasobject:
        for v in a.flat:
            b = v if isinstance(v, bytes) else str(v).encode("utf8")
            digest.update(len(b).to_bytes(8, "little"))
            digest.update(b)
    else:
        digest.update(np.ascontiguousarray(a).tobytes())


def _rows(ds):
    row_bytes = max(1, ds.dtype.itemsize * int(np.prod(ds.shape[1:])))
    return max(1, CHUNK_BYTES // row_bytes)


def dataset_digest(ds):
    h = hashlib.sha256()
    h.update(str(ds.shape).encode())
    h.update(str(ds.dtype).encode())
    if not ds.shape:
        _digest_values(ds[()], h)
    else:
        for start in range(0, ds.shape[0], _rows(ds)):
            _digest_values(ds[start:start + _rows(ds)], h)
    return h.hexdigest()


def _same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype.kind in "fc" and b.dtype.kind in "fc":
        return np.array_equal(a, b, equal_nan=True)
    return np.array_equal(a, b)


def _attributes_equal(a, b):
    return set(a.attrs) == set(b.attrs) and all(
        _same(a.attrs[k], b.attrs[k]) for k in a.attrs)


def _copy_attrs(src, dst):
    for k, v in src.attrs.items():
        dst.attrs[k] = v


def _create_like(parent, name, source, shape):
    # Reuse the HDF5 dataset creation property list so arbitrary compression
    # plugins, checksums, fill values, and allocation settings are preserved.
    dcpl = source.id.get_create_plist().copy()
    if source.is_virtual or source.external:
        raise ValueError(f"Cannot safely rebuild virtual/external dataset {source.name}")
    maxshape = list(source.maxshape) if source.maxshape is not None else list(shape)
    for axis, size in enumerate(shape):
        if maxshape[axis] is not None:
            maxshape[axis] = max(maxshape[axis], size)
    if shape:
        space = h5py.h5s.create_simple(shape, tuple(
            h5py.h5s.UNLIMITED if n is None else n for n in maxshape))
    else:
        space = h5py.h5s.create(h5py.h5s.SCALAR)
    dtype = source.id.get_type()
    dsid = h5py.h5d.create(parent.id, name.encode(), dtype, space, dcpl=dcpl)
    dst = h5py.Dataset(dsid)
    _copy_attrs(source, dst)
    return dst


def _strict_ids(ds, label, sorted_required=True):
    ids = np.asarray(ds, dtype=np.int64)
    if ids.ndim != 1 or (ids < 0).any() or len(np.unique(ids)) != len(ids):
        raise ValueError(f"Invalid or duplicate IDs: {label}")
    if sorted_required and ids.size > 1 and not np.all(ids[1:] > ids[:-1]):
        raise ValueError(f"IDs are not strictly sorted: {label}")
    return ids


def _classification(f):
    n = len(f["gid"])
    m = len(f["massive_gid"]) if "massive_gid" in f else 0
    result = {}
    for k, obj in f.items():
        if isinstance(obj, h5py.Group):
            result[k] = "stars" if k == "stars" else "copy"
        elif k in KEYS:
            result[k] = {"gid": "main", "massive_gid": "massive"}.get(k, "copy")
        elif k in MASSIVE_NAMES or k.startswith("massive_"):
            if obj.shape[:1] != (m,):
                raise ValueError(f"Massive field has unexpected shape: {k}")
            result[k] = "massive"
        elif obj.shape[:1] == (n,):
            result[k] = "main"
        elif m and obj.shape[:1] == (m,):
            result[k] = "massive"
        else:
            result[k] = "copy"
    return result


def _star_fields(f):
    s = f["stars"]
    gid = _strict_ids(s["gid"], "stars/gid", sorted_required=False)
    off = np.asarray(s["offset"], dtype=np.int64)
    if off.shape != (len(gid) + 1,) or off[0] != 0 or np.any(np.diff(off) < 0):
        raise ValueError("Malformed stars/offset")
    n = int(off[-1])
    fields = {}
    for k, ds in s.items():
        if k in ("gid", "offset"):
            continue
        if not isinstance(ds, h5py.Dataset) or not ds.shape:
            raise ValueError(f"Unrecognised stars entry: {k}")
        if k in ("gid_pre_relabel", "gid_unresolved_mask"):
            if ds.shape[0] != len(gid):
                raise ValueError(f"Malformed stars provenance field: {k}")
            fields[k] = "block"
        elif ds.shape[0] == n:
            fields[k] = "star"
        elif ds.shape[0] == len(gid):
            fields[k] = "block"
        else:
            raise ValueError(f"Unrecognised stars field shape: {k}")
    if not np.isin(gid, np.asarray(f["gid"])).all():
        raise ValueError("Stars contain a halo absent from main catalogue")
    return gid, off, fields


def _check_new_values(ds):
    if ds.dtype.kind not in "fc":
        return
    for start in range(0, len(ds), _rows(ds)):
        if not np.isfinite(ds[start:start + _rows(ds)]).all():
            raise ValueError(f"Non-finite recovered values: {ds.name}")


def _check_compatible(old, new):
    if old.shape[1:] != new.shape[1:] or old.dtype != new.dtype:
        raise ValueError(f"Recovered field shape/dtype mismatch: {old.name}")
    _check_new_values(new)


def _merge_rows(dst, old, new, old_ids, new_ids):
    # Each block uses a bounded read of old rows; new rows are inserted at
    # their sorted position without reordering either input individually.
    block = _rows(old)
    ni = out_start = 0
    for start in range(0, len(old_ids), block):
        end = min(start + block, len(old_ids))
        ne = len(new_ids) if end == len(old_ids) else np.searchsorted(
            new_ids, old_ids[end], side="left")
        a = old[start:end]
        b = new[ni:ne]
        gids = np.concatenate((old_ids[start:end], new_ids[ni:ne]))
        order = np.argsort(gids, kind="stable")
        combined = np.concatenate((a, b), axis=0)[order]
        dst[out_start:out_start + len(combined)] = combined
        out_start += len(combined)
        ni = ne
    if len(old_ids) == 0:
        for start in range(0, len(new_ids), block):
            dst[start:start + block] = new[start:start + block]


def _append_rows(dst, old, new, shift=0):
    for start in range(0, len(old), _rows(old)):
        stop = min(len(old), start + _rows(old))
        dst[start:stop] = old[start:stop]
    skip = 1 if shift else 0
    for start in range(skip, len(new), _rows(new)):
        values = new[start:start + _rows(new)]
        if shift:
            values = values + shift
        at = len(old) + start - skip
        dst[at:at + len(values)] = values


def _verify_selection(old, dst, indices=None):
    if old.dtype != dst.dtype or old.shape[1:] != dst.shape[1:]:
        raise ValueError(f"Preservation shape/dtype failure: {old.name}")
    if not _attributes_equal(old, dst):
        raise ValueError(f"Preservation attribute failure: {old.name}")
    if old.id.get_create_plist().get_nfilters() != dst.id.get_create_plist().get_nfilters():
        raise ValueError(f"Preservation filter failure: {old.name}")
    for i in range(old.id.get_create_plist().get_nfilters()):
        if old.id.get_create_plist().get_filter(i) != dst.id.get_create_plist().get_filter(i):
            raise ValueError(f"Preservation filter failure: {old.name}")
    h = hashlib.sha256()
    for start in range(0, len(old), _rows(old)):
        stop = min(len(old), start + _rows(old))
        a = old[start:stop]
        if indices is None:
            b = dst[start:stop]
        else:
            take = indices[start:stop]
            lo, hi = int(take[0]), int(take[-1]) + 1
            b = dst[lo:hi][take - lo]
        if not _same(a, b):
            raise ValueError(f"Preservation data failure: {old.name}[{start}:{stop}]")
        _digest_values(a, h)
    return h.hexdigest()


def _read_sparse_rows(ds, indices):
    """Read sorted rows without materializing the gaps between distant IDs."""
    indices = np.asarray(indices, dtype=np.int64)
    result = np.empty((len(indices),) + ds.shape[1:], dtype=ds.dtype)
    start = 0
    while start < len(indices):
        lo = int(indices[start])
        end = np.searchsorted(indices, lo + _rows(ds), side='left')
        take = indices[start:end]
        result[start:end] = ds[lo:int(take[-1])+1][take-lo]
        start = end
    return result


def _verify_copy(old, new, fingerprints):
    if not _attributes_equal(old, new):
        raise ValueError(f"Copied attributes differ: {old.name}")
    if isinstance(old, h5py.Group):
        if set(old) != set(new):
            raise ValueError(f"Copied group entries differ: {old.name}")
        for k in old:
            _verify_copy(old[k], new[k], fingerprints)
    else:
        a, b = dataset_digest(old), dataset_digest(new)
        if a != b:
            raise ValueError(f"Copied dataset differs: {old.name}")
        fingerprints[old.name] = a


def build(original, recovered, allowed_path, output):
    original, recovered, output = map(Path, (original, recovered, output))
    if output.exists():
        raise FileExistsError(output)
    states = {"original": file_state(original), "recovered": file_state(recovered),
              "allowed_gids": file_state(allowed_path)}
    allowed = np.asarray(np.load(allowed_path), dtype=np.int64)
    if len(allowed) != len(np.unique(allowed)):
        raise ValueError("Duplicate allowed IDs")
    fingerprints = {}
    with h5py.File(original, "r") as old, h5py.File(recovered, "r") as new:
        old_ids = _strict_ids(old["gid"], "original/gid")
        new_ids = _strict_ids(new["gid"], "recovered/gid")
        if not len(new_ids) or not np.isin(new_ids, allowed).all():
            raise ValueError("Recovered IDs must be a nonempty subset of audited missing IDs")
        if np.isin(new_ids, old_ids).any():
            raise ValueError("Recovered IDs already exist in original")
        if "outside_only/gid" in old and np.isin(new_ids, old["outside_only/gid"][:]).any():
            raise ValueError("Recovered IDs overlap original outside_only")
        if "outside_only/gid" in new and len(new["outside_only/gid"]):
            raise ValueError("Recovered catalogue must not introduce outside_only objects")
        classes = _classification(old)
        old_m = _strict_ids(old["massive_gid"], "original/massive_gid") if "massive_gid" in old else np.array([], dtype=np.int64)
        new_m = _strict_ids(new["massive_gid"], "recovered/massive_gid") if "massive_gid" in new else np.array([], dtype=np.int64)
        if not np.isin(new_m, new_ids).all() or np.isin(new_m, old_m).any():
            raise ValueError("Invalid recovered massive IDs")
        if "massive_gid" not in old and len(new_m):
            raise ValueError("Original lacks massive schema; explicit schema extension required")
        for k, kind in classes.items():
            if kind in ("main", "massive"):
                if k not in new:
                    raise ValueError(f"Missing recovered field: {k}")
                _check_compatible(old[k], new[k])
                expected = len(new_ids) if kind == "main" else len(new_m)
                if new[k].shape[:1] != (expected,):
                    raise ValueError(f"Recovered field leading dimension mismatch: {k}")
        if "bin_edges_eV" in old and ("bin_edges_eV" not in new or not _same(old["bin_edges_eV"][:], new["bin_edges_eV"][:])):
            raise ValueError("Spectral bin edges differ")
        for key in ("redshift", "Redshift", "snap", "snapshot", "dtm", "f_cloud"):
            if key in old.attrs and key in new.attrs and not _same(old.attrs[key], new.attrs[key]):
                raise ValueError(f"Catalogue physical metadata differ: {key}")
        star_info = None
        if "stars" in old:
            if "stars" not in new:
                raise ValueError("Recovered catalogue lacks stars")
            og, oo, of = _star_fields(old)
            ng, no, nf = _star_fields(new)
            if set(ng) != set(new_ids) or np.any(np.diff(no) <= 0):
                raise ValueError("Each recovered halo requires a nonempty stars block")
            if of != nf:
                raise ValueError(f"Recovered stars schema differs: original={of}, new={nf}")
            for k in of:
                _check_compatible(old["stars"][k], new["stars"][k])
            star_info = og, oo, ng, no
        extra = set(new) - set(old) - {"outside_only"}
        if extra:
            raise ValueError(f"Recovered fields absent from original schema: {sorted(extra)}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(output, "w") as dst:
            _copy_attrs(old, dst)
            for k, kind in classes.items():
                print(f'[BUILD] {k}: {kind}', flush=True)
                if kind in ("main", "massive"):
                    oi, ni = (old_ids, new_ids) if kind == "main" else (old_m, new_m)
                    d = _create_like(dst, k, old[k], (len(oi) + len(ni),) + old[k].shape[1:])
                    _merge_rows(d, old[k], new[k], oi, ni)
                elif kind == "stars":
                    og, oo, ng, no = star_info
                    sg = dst.create_group("stars")
                    _copy_attrs(old[k], sg)
                    for field, ods in old[k].items():
                        nds = new[k][field]
                        offset = field == "offset"
                        size = len(ods) + len(nds) - int(offset)
                        d = _create_like(sg, field, ods, (size,) + ods.shape[1:])
                        if offset:
                            for start in range(0, len(ods), _rows(ods)):
                                stop = min(len(ods), start + _rows(ods))
                                d[start:stop] = ods[start:stop]
                            for start in range(1, len(nds), _rows(nds)):
                                values = nds[start:start + _rows(nds)] + int(oo[-1])
                                at = len(ods) + start - 1
                                d[at:at + len(values)] = values
                        else:
                            _append_rows(d, ods, nds)
                else:
                    old.copy(k, dst, name=k)
            dst.flush()
        with h5py.File(output, "r") as dst:
            final_ids = _strict_ids(dst["gid"], "candidate/gid")
            old_pos = np.searchsorted(final_ids, old_ids)
            new_pos = np.searchsorted(final_ids, new_ids)
            final_m = np.asarray(dst["massive_gid"]) if "massive_gid" in dst else np.array([], dtype=np.int64)
            for k, kind in classes.items():
                print(f'[VERIFY] {k}: {kind}', flush=True)
                if kind in ("main", "massive"):
                    op = old_pos if kind == "main" else np.searchsorted(final_m, old_m)
                    np_ = new_pos if kind == "main" else np.searchsorted(final_m, new_m)
                    fingerprints[k] = _verify_selection(old[k], dst[k], op)
                    # Metadata comes from original, so recovered metadata need
                    # not match; compare its newly inserted values directly.
                    for start in range(0, len(new[k]), _rows(new[k])):
                        take = np_[start:start + _rows(new[k])]
                        if len(take) and not _same(new[k][start:start + len(take)], _read_sparse_rows(dst[k], take)):
                            raise ValueError(f"Recovered values changed: {k}")
                elif kind == "stars":
                    _star_fields(dst)
                    for field in old[k]:
                        fingerprints[f"stars/{field}"] = _verify_selection(old[k][field], dst[k][field])
                        ods, nds, dds = old[k][field], new[k][field], dst[k][field]
                        begin = 1 if field == "offset" else 0
                        for start in range(begin, len(nds), _rows(nds)):
                            expected = nds[start:start + _rows(nds)]
                            if field == "offset":
                                expected = expected + int(star_info[1][-1])
                            at = len(ods) + start - begin
                            if not _same(expected, dds[at:at+len(expected)]):
                                raise ValueError(f"Recovered stars changed: {field}")
                else:
                    _verify_copy(old[k], dst[k], fingerprints)
            if not _attributes_equal(old, dst):
                raise ValueError("Root attributes changed")
    for label, path in (("original", original), ("recovered", recovered), ("allowed_gids", allowed_path)):
        if file_state(path) != states[label]:
            raise RuntimeError(f"Input changed during merge: {label}")
    manifest = {"version": 1, "validated": True, "created_unix": time.time(),
                "inputs": states, "candidate": file_state(output),
                "original_rows": len(old_ids), "recovered_rows": len(new_ids),
                "final_rows": len(old_ids) + len(new_ids),
                "recovered_gids": new_ids.tolist(),
                "original_dataset_sha256": fingerprints,
                "classes": classes}
    manifest_path = Path(str(output) + ".validation.json")
    with manifest_path.open("x") as fh:
        json.dump(manifest, fh, indent=2)
        fh.write("\n")
    print(json.dumps({"candidate": str(output), "validated": True,
                      "added": len(new_ids), "manifest": str(manifest_path)}), flush=True)
    return manifest


def _file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as fh:
        for block in iter(lambda: fh.read(CHUNK_BYTES), b''):
            digest.update(block)
    return digest.hexdigest()


def _copy_verified(source, backup):
    if backup.exists():
        raise FileExistsError(backup)
    partial = backup.with_name(backup.name + '.partial-' + uuid.uuid4().hex)
    digest = hashlib.sha256()
    with source.open('rb') as src, partial.open('xb') as dst:
        for block in iter(lambda: src.read(CHUNK_BYTES), b''):
            digest.update(block)
            dst.write(block)
        dst.flush()
        os.fsync(dst.fileno())
    if _file_digest(partial) != digest.hexdigest():
        raise RuntimeError(f'Rollback copy verification failed: {partial}')
    # Exclusive creation prevents replacing an existing rollback file.
    os.link(partial, backup)
    partial.unlink()
    return digest.hexdigest()


def publish(candidate, original, backup, aliases=()):
    candidate, original = map(Path, (candidate, original))
    backup = Path(backup) if backup is not None else None
    aliases = [Path(p) for p in aliases]
    targets = [original] + aliases
    if len({str(p.absolute()) for p in targets}) != len(targets):
        raise ValueError('Duplicate publication paths')
    manifest_path = Path(str(candidate) + ".validation.json")
    with manifest_path.open() as fh:
        manifest = json.load(fh)
    lockpath = Path(str(original) + ".recovery.lock")
    with lockpath.open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not manifest.get("validated"):
            raise ValueError("Candidate is not validated")
        if not same_file_state(file_state(original), manifest["inputs"]["original"]) or not same_file_state(file_state(candidate), manifest["candidate"]):
            raise RuntimeError("Source/candidate changed since validation")
        if original.stat().st_dev != candidate.stat().st_dev:
            raise ValueError("Candidate and original must share a filesystem")
        if any(not p.exists() or p.is_symlink() or not os.path.samefile(p, original) for p in aliases):
            raise ValueError('Each publication alias must be an existing hardlink to original')
        if backup is not None and backup.exists():
            raise FileExistsError(backup)
        backup_digest = None
        if backup is not None:
            if original.stat().st_dev == backup.parent.stat().st_dev:
                os.link(original, backup)
            else:
                backup_digest = _copy_verified(original, backup)
        if not same_file_state(file_state(original), manifest['inputs']['original']):
            raise RuntimeError('Original changed while creating rollback copy')
        if not same_file_state(file_state(candidate), manifest['candidate']):
            raise RuntimeError('Candidate changed while creating rollback copy')
        if any(not p.exists() or p.is_symlink() or not os.path.samefile(p, original) for p in aliases):
            raise RuntimeError('Publication alias changed while creating rollback copy')
        fd = os.open(candidate, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        # Keep the original inode locally until all aliases have switched.
        # This allows rollback of a partial switch even with a remote backup.
        token = uuid.uuid4().hex
        guard = original.with_name(original.name + '.rollback-' + token)
        os.link(original, guard)
        temporary, switched = [], []
        try:
            for target in targets:
                temp = target.with_name(target.name + '.publish-' + token)
                os.link(candidate, temp)
                temporary.append(temp)
            for temp, target in zip(temporary, targets):
                os.replace(temp, target)
                switched.append(target)
        except Exception:
            for target in switched:
                temp = target.with_name(target.name + '.restore-' + token)
                os.link(guard, temp)
                os.replace(temp, target)
            for temp in temporary:
                if temp.exists():
                    temp.unlink()
            guard.unlink()
            raise
        for parent in {p.parent for p in targets}:
            dirfd = os.open(parent, os.O_DIRECTORY)
            try:
                os.fsync(dirfd)
            finally:
                os.close(dirfd)
        if not all(os.path.samefile(p, candidate) for p in targets):
            raise RuntimeError(f'Publication alias mismatch; rollback inode retained at {guard}')
        manifest["published_unix"] = time.time()
        manifest["published"] = file_state(original)
        manifest["rollback"] = file_state(backup) if backup is not None else None
        manifest['backup_policy'] = 'retain' if backup is not None else 'none'
        manifest['rollback_sha256'] = backup_digest
        manifest['published_aliases'] = [file_state(p) for p in aliases]
        with Path(str(original) + ".recovery-publication.json").open("w") as fh:
            json.dump(manifest, fh, indent=2)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        candidate.unlink()
        guard.unlink()
    print(json.dumps({"published": str(original), "rollback": str(backup) if backup is not None else None}), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    create = sub.add_parser("build")
    create.add_argument("--original", required=True)
    create.add_argument("--recovered", required=True)
    create.add_argument("--allowed-gids", required=True)
    create.add_argument("--output", required=True)
    pub = sub.add_parser("publish")
    pub.add_argument("--candidate", required=True)
    pub.add_argument("--original", required=True)
    backup_mode = pub.add_mutually_exclusive_group(required=True)
    backup_mode.add_argument("--backup")
    backup_mode.add_argument("--no-backup", action='store_true')
    pub.add_argument("--alias", action='append', default=[])
    args = ap.parse_args()
    if args.action == "build":
        build(args.original, args.recovered, args.allowed_gids, args.output)
    else:
        publish(args.candidate, args.original, args.backup, args.alias)


if __name__ == "__main__":
    main()
