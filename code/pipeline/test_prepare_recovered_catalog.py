import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from prepare_recovered_catalog import (read_rows, packed_particle_fields,
                                       corrected_fields, verify_star_membership,
                                       write_recovered, roundoff_safe_points)
from merge_recovered_catalog import build


def test_grid_endpoint_roundoff_does_not_zero_a_source():
    from scipy.interpolate import RegularGridInterpolator
    grid = (np.array([-5., -1.]), np.array([-3., 2.]))
    interp = RegularGridInterpolator(grid, np.ones((2, 2)), bounds_error=False, fill_value=0.)
    points = np.array([[-5.00000048, -3.0000000000000004], [-5.001, -3.], [-1., 2.00000001]])
    safe = roundoff_safe_points(points, interp.grid)
    assert np.array_equal(interp(safe), [1., 0., 1.])
    assert points[0, 0] < -5.


def test_sparse_rows_preserve_requested_order(tmp_path):
    with h5py.File(tmp_path/'f.h5', 'w') as f:
        x = np.arange(120).reshape(40, 3)
        f['x'] = x
        ids = [30, 0, 30, 9, 39]
        assert np.array_equal(read_rows(f['x'], ids, span=4), x[ids])
        assert read_rows(f['x'], [], span=4).shape == (0, 3)
        with pytest.raises(ValueError):
            read_rows(f['x'], [40])


def test_packed_reads_keep_group_order_and_skip_gaps(tmp_path):
    with h5py.File(tmp_path/'s.h5', 'w') as f:
        f['id'] = np.arange(100)
        fields, offsets = packed_particle_fields(f, [40, 2, 10], [3, 2, 0], ['id'])
        assert np.array_equal(fields['id'], [40, 41, 42, 2, 3])
        assert np.array_equal(offsets, [0, 3, 5, 5])
        with pytest.raises(ValueError, match='overlap'):
            packed_particle_fields(f, [1, 2], [3, 4], ['id'])


def raw_fixture():
    r = dict(gid=np.array([3, 9]), Ndot_int=np.array([100., 200.]),
             f_esc=np.array([0.4, 0.6]))
    for key in ('f_abs', 'f_HI', 'f_HeI', 'f_HeII'):
        r[key] = np.array([0.1, 0.1])
    r.update(massive_gid=np.array([9]), bin_Ndot=np.array([[60., 80., 60.]]),
             bin_f_esc=np.array([[0.4, 0.7, 0.9]]))
    return r


def test_outside_correction_aligns_massive_subset():
    raw = raw_fixture()
    bins = np.array([[0., 0., 0.], [2., 3., 5.]])
    out = corrected_fields(raw, np.array([5., 10.]), bins,
                            np.array([13.6, 24.59, 54.42, 100.]))
    assert np.array_equal(out['bin_Ndot_outside'], bins[1:])
    assert np.allclose(out['Ndot_esc_corr'], [40.9, 121.8])
    assert np.allclose(out['Ndot_int_corr'], [105., 210.])
    assert np.allclose(out['f_esc_HI_corr'], [(60*0.4 + 0.18*2)/62])
    assert np.allclose(out['f_HI_corr'], [10/105, 20/210])


def test_membership_checks_particle_ids_not_block_position():
    star = dict(gid=np.array([9, 3]), offset=np.array([0, 1, 3]),
                particle_ids=np.array([21, 12, 10]))
    verify_star_membership([3, 9], np.array([10, 11, 12, 20, 21]), [0, 3, 5], star)
    star['particle_ids'][0] = 12
    with pytest.raises(ValueError):
        verify_star_membership([3, 9], np.array([10, 11, 12, 20, 21]), [0, 3, 5], star)


def test_recovered_schema_can_build_preserving_union(tmp_path):
    original, recovered, candidate = [tmp_path/n for n in ('old.h5', 'new.h5', 'union.h5')]
    raw = raw_fixture()
    edges = np.array([13.6, 24.59, 54.42, 100.])
    corr = corrected_fields(raw, np.array([5., 10.]), np.array([[0., 0., 0.], [2., 3., 5.]]), edges)
    with h5py.File(original, 'w') as f:
        f.attrs['Redshift'] = 6.
        f['gid'] = np.array([1, 5], dtype=np.int64)
        f['massive_gid'] = np.array([5], dtype=np.int64)
        f['bin_edges_eV'] = edges
        for k, v in dict(raw, **corr).items():
            if k not in f:
                f[k] = v
        f['stars/gid'] = np.array([1, 5], dtype=np.int64)
        f['stars/offset'] = np.array([0, 1, 2], dtype=np.int64)
        f['stars/particle_ids'] = np.array([100, 500], dtype=np.int64)
        f['stars/gid_pre_relabel'] = np.array([1, 5], dtype=np.int64)
        f['stars/gid_unresolved_mask'] = np.zeros(2, dtype=np.uint8)
        f['outside_only/gid'] = np.array([7], dtype=np.int64)
    star = dict(gid=np.array([9, 3]), offset=np.array([0, 1, 2]), particle_ids=np.array([900, 300]))
    write_recovered(original, recovered, raw, star, {}, np.array([5., 10.]),
                    np.array([[0., 0., 0.], [2., 3., 5.]]), edges)
    allowed = tmp_path/'allowed.npy'
    np.save(allowed, raw['gid'])
    report = build(original, recovered, allowed, candidate)
    assert report['validated']
    with h5py.File(candidate) as f:
        assert np.array_equal(f['gid'][:], [1, 3, 5, 9])
        assert np.array_equal(f['stars/particle_ids'][:], [100, 500, 900, 300])
        assert np.array_equal(f['outside_only/gid'][:], [7])
    from merge_recovered_catalog import publish
    from revalidate_published_recovery import revalidate
    publish(candidate, original, None)
    assert revalidate(original)['validated']
    with h5py.File(original, 'r+') as f:
        f['Ndot_int'][0] += 1
    with pytest.raises(ValueError, match='Original values changed'):
        revalidate(original)


def publication_files(tmp_path):
    import os
    from merge_recovered_catalog import file_state
    old, new, alias, backup = [tmp_path/n for n in ('old', 'candidate', 'alias', 'backup')]
    old.write_bytes(b'old catalogue')
    new.write_bytes(b'new validated catalogue')
    os.link(old, alias)
    Path(str(new)+'.validation.json').write_text(json.dumps(dict(
        validated=True, inputs=dict(original=file_state(old)), candidate=file_state(new))))
    return old, new, alias, backup


def test_publication_updates_both_aliases_with_rollback(tmp_path):
    import os
    from merge_recovered_catalog import publish
    old, new, alias, backup = publication_files(tmp_path)
    publish(new, old, backup, [alias])
    assert old.read_bytes() == b'new validated catalogue'
    assert os.path.samefile(old, alias)
    assert backup.read_bytes() == b'old catalogue'
    assert not new.exists()


def test_publication_rolls_back_first_alias_on_second_failure(tmp_path, monkeypatch):
    import os
    from merge_recovered_catalog import publish
    old, new, alias, backup = publication_files(tmp_path)
    real_replace = os.replace
    def fail_alias(src, dst):
        if Path(dst) == alias:
            raise OSError('injected second-alias failure')
        return real_replace(src, dst)
    monkeypatch.setattr(os, 'replace', fail_alias)
    with pytest.raises(OSError):
        publish(new, old, backup, [alias])
    assert old.read_bytes() == b'old catalogue'
    assert os.path.samefile(old, alias)
    assert new.exists()


def test_publication_rejects_changed_original(tmp_path):
    from merge_recovered_catalog import publish
    old, new, alias, backup = publication_files(tmp_path)
    old.write_bytes(b'changed since validation')
    with pytest.raises(RuntimeError):
        publish(new, old, backup, [alias])
    assert not backup.exists()


def test_verified_backup_copy_is_exact_and_exclusive(tmp_path):
    from merge_recovered_catalog import _copy_verified, _file_digest
    src, dst = tmp_path/'source', tmp_path/'backup'
    src.write_bytes(b'test catalogue' * 10000)
    assert _copy_verified(src, dst) == _file_digest(src)
    assert src.read_bytes() == dst.read_bytes()
    with pytest.raises(FileExistsError):
        _copy_verified(src, dst)


def test_publication_without_retained_backup(tmp_path):
    import os
    from merge_recovered_catalog import publish
    old, new, alias, backup = publication_files(tmp_path)
    publish(new, old, None, [alias])
    assert old.read_bytes() == b'new validated catalogue'
    assert os.path.samefile(old, alias)
    assert not backup.exists() and not new.exists()
    assert not list(tmp_path.glob('*.rollback-*'))
    report = json.loads(Path(str(old)+'.recovery-publication.json').read_text())
    assert report['rollback'] is None and report['backup_policy'] == 'none'


def test_no_backup_mode_still_rolls_back_failed_switch(tmp_path, monkeypatch):
    import os
    from merge_recovered_catalog import publish
    old, new, alias, backup = publication_files(tmp_path)
    real_replace = os.replace
    def fail_alias(src, dst):
        if Path(dst) == alias:
            raise OSError('injected second-alias failure')
        return real_replace(src, dst)
    monkeypatch.setattr(os, 'replace', fail_alias)
    with pytest.raises(OSError):
        publish(new, old, None, [alias])
    assert old.read_bytes() == b'old catalogue'
    assert os.path.samefile(old, alias)
    assert new.exists() and not backup.exists()


def test_optional_production_alias(tmp_path):
    import os
    from publish_complete_recovery import existing_aliases
    (tmp_path/'catalogs_newgc').mkdir()
    (tmp_path/'catalogs').mkdir()
    original = tmp_path/'catalogs_newgc'/'ion_066_dtm.hdf5'
    alias = tmp_path/'catalogs'/original.name
    original.write_bytes(b'catalogue')
    assert existing_aliases(original) == []
    os.link(original, alias)
    assert existing_aliases(original) == [alias]
    alias.unlink()
    alias.write_bytes(b'different catalogue')
    with pytest.raises(ValueError):
        existing_aliases(original)
    alias.unlink()
    alias.symlink_to(tmp_path/'missing')
    with pytest.raises(ValueError):
        existing_aliases(original)


def test_sparse_verification_reads_bounded_spans(monkeypatch):
    import merge_recovered_catalog as merger
    monkeypatch.setattr(merger, 'CHUNK_BYTES', 32)
    class Dataset:
        shape = (10001, 2)
        dtype = np.dtype('float64')
        def __getitem__(self, rows):
            assert rows.stop - rows.start <= 2
            return np.repeat(np.arange(rows.start, rows.stop)[:, None], 2, axis=1)
    assert np.array_equal(merger._read_sparse_rows(Dataset(), [0, 1, 5000, 10000]),
                          [[0, 0], [1, 1], [5000, 5000], [10000, 10000]])


def test_portable_identity_ignores_only_device_number():
    from merge_recovered_catalog import same_file_state
    original = dict(path='/catalogue', size=10, inode=99, mtime_ns=123, device=55)
    assert same_file_state(original, dict(original, device=226))
    for key, changed in [('path', '/other'), ('size', 11), ('inode', 100), ('mtime_ns', 124)]:
        assert not same_file_state(original, dict(original, **{key: changed}))


def test_publish_accepts_checkpoint_from_another_node(tmp_path):
    from merge_recovered_catalog import publish
    old, new, alias, backup = publication_files(tmp_path)
    checkpoint = Path(str(new)+'.validation.json')
    record = json.loads(checkpoint.read_text())
    record['candidate']['device'] = -1
    record['inputs']['original']['device'] = -1
    checkpoint.write_text(json.dumps(record))
    publish(new, old, None, [alias])
    assert old.read_bytes() == b'new validated catalogue'
