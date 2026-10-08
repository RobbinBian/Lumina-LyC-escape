import numpy as np
import pytest

from audit_published_recovery import coverage


def test_complete_eligible_recovery_can_leave_uncovered_sources():
    stats, missing = coverage(np.array([1, 2, 3, 5]), np.array([10., 20., 30., 40.]),
                              np.array([1, 2]), np.array([3]), np.array([2]))
    assert stats['N_miss'] == 0
    assert stats['F_miss_int_percent'] == 40.
    assert np.array_equal(missing, [False, False, False, True])


def test_eligible_omission_is_not_hidden_by_outer_population():
    stats, _ = coverage(np.array([1, 2]), np.array([10., 20.]),
                        np.array([1]), np.array([2]), np.array([2]))
    assert stats['N_miss'] == 1
    assert stats['F_miss_int_percent'] == 0.


@pytest.mark.parametrize('main,outer', [([1, 1], [2]), ([1], [1, 2]), ([1, 4], [2])])
def test_invalid_membership_fails(main, outer):
    with pytest.raises(ValueError):
        coverage(np.array([1, 2, 3]), np.ones(3), np.array(main), np.array(outer), np.array([], dtype=int))


def test_final_audit_reads_published_files_and_retains_residuals(tmp_path, monkeypatch):
    import json
    import h5py
    from audit_published_recovery import main
    from merge_recovered_catalog import file_state
    from prepare_rt_recovery import identity
    root = tmp_path
    cats, campaign = root/'catalogs_newgc', root/'campaign'
    old = root/'figures/halo_selection_verification_20260909'
    sim = root/'simtree/above'
    for p in (cats, campaign, old, sim):
        p.mkdir(parents=True)
    np.save(old/'reconciliation_001_rt_missing.npy', np.array([2]))
    with h5py.File(cats/'muv_001.hdf5', 'w') as f:
        f['gid'] = [1, 2, 3, 4]
        f['Ndot_bpass'] = [10., 20., 30., 40.]
        f.attrs['Redshift'] = 5.
    with h5py.File(sim/'fof_subhalo_tab_001.hdf5', 'w') as f:
        f.create_group('Header').attrs['HubbleParam'] = 0.6766
        f['Group/Group_M_Crit200'] = [0., 500., 600., 1., 1.]
    inputs, published = [], []
    for model in ('dtm', 'dustfree'):
        path = cats/f'ion_001_{model}.hdf5'
        with h5py.File(path, 'w') as f:
            f['gid'] = [1, 2]
            f['outside_only/gid'] = [3]
        inputs.append(identity(path))
        published.append(dict(name=path.name, published=file_state(path), added_rows=1))
        path.with_name(path.name+'.recovery-publication.json').write_text(json.dumps(
            dict(backup_policy='none', rollback=None, published_aliases=[])))
    (campaign/'publication.json').write_text(json.dumps(dict(status='complete', files=published, added_model_rows=2)))
    parent = root/'parent.json'
    parent.write_text(json.dumps(dict(input_catalogues=inputs)))
    monkeypatch.setattr('sys.argv', ['audit', '--root', str(root), '--catalogs', str(cats),
                                  '--campaign', str(campaign), '--parent', str(parent)])
    main()
    result = json.loads((campaign/'coverage/summary.json').read_text())
    assert result['status'] == 'complete' and result['recovered_halos'] == 1
    row = result['snapshots'][0]
    assert row['N_miss'] == 0 and row['F_miss_int_percent'] == 40.
    assert row['high_mass']['source_hosts'] == 2 and row['high_mass']['missing_hosts'] == 0
    assert np.array_equal(np.load(campaign/'coverage/uncovered_001.npz')['gid'], [4])
