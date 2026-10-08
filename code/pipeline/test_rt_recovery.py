import ast
from pathlib import Path

import h5py
import numpy as np
import pytest

from prepare_rt_recovery import split_targets
from run_recovery_campaign_task import pipeline_command, validate_partials


def test_partition_exact_coverage_and_no_pilot_overlap():
    targets = {86: np.arange(12), 121: np.array([1, 2, 7477])}
    counts = {86: np.ones(12, dtype=int), 121: np.array([100000, 12, 3796])}
    tasks = split_targets(targets, counts, [(86, 4, 'pilot_small'), (121, 7477, 'pilot_massive')], bulk_size=3)
    assert [t['index'] for t in tasks] == list(range(len(tasks)))
    for snap, expected in targets.items():
        actual = [g for t in tasks if t['snap'] == snap for g in t['gids']]
        assert sorted(actual) == sorted(expected)
        assert len(actual) == len(set(actual))
    assert all(len(t['gids']) <= 3 for t in tasks if t['group'] == 'bulk')
    assert any(t['group'] == 'large' and t['gids'] == [1] for t in tasks)


@pytest.mark.parametrize('ids,counts', [([1,1], [1,1]), ([-1], [1]), ([1], [0]), ([1,2], [1])])
def test_partition_rejects_invalid_input(ids, counts):
    with pytest.raises(ValueError):
        split_targets({1: ids}, {1: counts})


def test_pilot_must_belong_to_inventory_once():
    with pytest.raises(ValueError):
        split_targets({1:[2]}, {1:[1]}, [(1,2,'pilot_small'), (1,2,'pilot_massive')])


def test_pipeline_command_preserves_task_scope(tmp_path):
    m = dict(campaign=str(tmp_path/'meta'), storage=str(tmp_path/'new'), pipeline='/src/pipeline_halo.py',
             simpath='/sim/above', colt_exe='/colt/colt_nompi')
    t = dict(snap=121, index=42, gid_file='/tasks/42.npy', n_parallel=1, checkpoint_every=1)
    cmd = pipeline_command(m, t, python='/python')
    assert '--num-tasks' not in cmd
    assert '--merge' not in cmd and '--use-daemon' not in cmd
    for option, value in (('--task-id','42'), ('--dtm','both'), ('--batch-size','0'),
                          ('--gid-file','/tasks/42.npy'), ('--prescreen-batch-size','1')):
        assert cmd[cmd.index(option)+1] == value
    assert cmd[cmd.index('--catalogs-dir')+1] == str(tmp_path/'new/catalogs')


def write_partial(base, model, gids=(3,), massive=False):
    folder = base/f'partial_snap121_{model}'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/'partial_0000.hdf5'
    with h5py.File(path, 'w') as f:
        f['gid'] = gids
        f['Ndot_int'] = np.ones(len(gids))*1e50
        for key in ('f_esc','f_HI','f_HeI','f_HeII','f_abs'):
            f[key] = np.ones(len(gids))*0.1
        f['f_src'] = np.ones(len(gids))*0.5
        f['stars/gid'] = gids
        f['stars/offset'] = np.arange(len(gids)+1)
        f['stars/Ndot_int'] = np.ones(len(gids))*1e50
        f['stars/Ndot_esc'] = np.ones(len(gids))*1e49
        if massive:
            f['massive_gid'] = gids
            for key in ('bin_Ndot','bin_f_esc','map','mu','radial_avg'):
                f[key] = np.ones((len(gids),31))*0.1
    return path


@pytest.fixture
def task():
    return dict(index=0, snap=121, gids=[3], group='bulk')


def test_validation_requires_both_models(tmp_path, task):
    write_partial(tmp_path, 'dtm')
    with pytest.raises(ValueError, match='dustfree'):
        validate_partials(tmp_path, task)
    write_partial(tmp_path, 'dustfree')
    assert validate_partials(tmp_path, task)['dtm']['halos'] == 1


@pytest.mark.parametrize('mutation', ['nan', 'duplicate', 'offset', 'extra_gid', 'missing_stars'])
def test_validation_rejects_bad_results(tmp_path, task, mutation):
    p=write_partial(tmp_path, 'dtm', gids=(3,3) if mutation=='duplicate' else (3,))
    write_partial(tmp_path, 'dustfree')
    with h5py.File(p,'r+') as f:
        if mutation=='nan':
            f['f_esc'][0]=np.nan
        elif mutation=='offset':
            f['stars/offset'][-1]=20
        elif mutation=='extra_gid':
            f['gid'][0]=4
        elif mutation=='missing_stars':
            del f['stars']
    with pytest.raises(ValueError):
        validate_partials(tmp_path, task)


def test_massive_pilot_requires_spectra_and_maps(tmp_path, task):
    task['group']='pilot_massive'
    write_partial(tmp_path,'dtm')
    write_partial(tmp_path,'dustfree')
    with pytest.raises(ValueError, match='detailed'):
        validate_partials(tmp_path,task)
    write_partial(tmp_path,'dtm',massive=True)
    write_partial(tmp_path,'dustfree',massive=True)
    assert validate_partials(tmp_path,task)['dtm']['massive_halos']==1


def test_pipeline_defaults_preserved():
    tree=ast.parse(Path(__file__).with_name('pipeline_halo.py').read_text())
    defaults={}
    for node in ast.walk(tree):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='add_argument':
            if node.args and isinstance(node.args[0],ast.Constant):
                defaults[node.args[0].value]={k.arg:k.value for k in node.keywords}.get('default')
    assert ast.literal_eval(defaults['--checkpoint-every'])==200
    assert isinstance(defaults['--prescreen-batch-size'],ast.Name)
    assert defaults['--prescreen-batch-size'].id=='PRESCREEN_BATCH_SIZE'


def test_native_packet_weight_can_exceed_unity(tmp_path, task):
    for model in ('dtm', 'dustfree'):
        path = write_partial(tmp_path, model)
        with h5py.File(path, 'r+') as f:
            f['f_src'][0] = 1.006
            f['f_esc'][0] = 1.004
            for key in ('f_HI', 'f_HeI', 'f_HeII', 'f_abs'):
                f[key][0] = 0.0005
    assert validate_partials(tmp_path, task)['dtm']['halos'] == 1


@pytest.mark.parametrize('field,value', [('f_src', 0), ('f_src', np.nan),
                                        ('f_esc', 0.6), ('f_HI', -0.01),
                                        ('f_abs', 0.05)])
def test_native_packet_validation_rejects_nonconservation(tmp_path, task, field, value):
    path = write_partial(tmp_path, 'dtm')
    write_partial(tmp_path, 'dustfree')
    with h5py.File(path, 'r+') as f:
        f[field][0] = value
    with pytest.raises(ValueError):
        validate_partials(tmp_path, task)


def test_spectral_cache_is_private_to_worker(tmp_path, monkeypatch):
    import run_colt
    template = tmp_path / 'template.yaml'
    template.write_text('cached_source_file_Z_age: /shared/cache.hdf5\nsource_file_Z_age: /shared/bpass.hdf5\n')
    monkeypatch.setattr(run_colt, 'COLT_TEMPLATE', str(template))
    for pid in (101, 102):
        monkeypatch.setattr(run_colt.os, 'getpid', lambda: pid)
        path = run_colt.generate_colt_config(86, pid, '/ic', '/out', str(tmp_path),
                                             source_file='/private/task/bpass.hdf5')
        assert f'cached_source_file_Z_age: /private/task/spec_Z_age_cache_{pid}.hdf5' in Path(path).read_text()


def test_retry_only_selects_absent_halos(tmp_path, task):
    from prepare_rt_recovery_retry import audit_campaign
    task['gids'] = [3, 4]
    for model in ('dtm', 'dustfree'):
        write_partial(tmp_path / 'catalogs', model)
    reports, missing = audit_campaign(dict(storage=str(tmp_path), tasks=[task]))
    assert missing == {121: [4]}
    assert reports[0]['available_halos'] == 1
    assert reports[0]['status'] == 'partial'
    assert task['gids'] == [3, 4]


def test_retry_refuses_one_model_only_output(tmp_path, task):
    from prepare_rt_recovery_retry import audit_campaign
    write_partial(tmp_path / 'catalogs', 'dtm')
    with pytest.raises(ValueError, match='One-model-only'):
        audit_campaign(dict(storage=str(tmp_path), tasks=[task]))
