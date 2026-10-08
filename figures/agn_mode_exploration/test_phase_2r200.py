"""Numerical geometry and conservation checks for the 2 R200 extension."""
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

import phase_2r200 as p


class GeometryTests(unittest.TestCase):
    def test_periodic_overlaps_match_brute_force(self):
        rng = np.random.default_rng(11)
        centres = np.r_[rng.uniform(0,10,(12,3)), [[.1,0,0],[9.9,0,0]]]
        radii = np.r_[rng.uniform(.2,2,12), [.5,.3]]
        xyz = np.r_[rng.uniform(0,10,(100,3)), [[9.95,0,0],[.02,0,0]]]
        ci,hi,delta = p.periodic_matches(xyz,centres,radii,10.)
        brute = xyz[:,None,:]-centres[None,:,:]
        brute -= 10*np.rint(brute/10)
        expected = set(zip(*np.nonzero(np.linalg.norm(brute,axis=-1)<=radii)))
        self.assertEqual(set(zip(ci,hi)),expected)
        self.assertIn((100,12),expected)
        self.assertIn((100,13),expected)
        np.testing.assert_allclose(delta,brute[ci,hi])

    def test_sparse_reads_preserve_row_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            with h5py.File(Path(tmp)/'rows.h5','w') as f:
                data=np.arange(300000,dtype=np.int64)
                d=f.create_dataset('data',data=data)
                rows=np.array([2,4,7,101,102])
                np.testing.assert_array_equal(p.read_rows(d,1000,250000,rows,block=64),data[rows+1000])
                rows=np.arange(200000)
                np.testing.assert_array_equal(p.read_rows(d,1000,250000,rows),data[rows+1000])


class RayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        values=np.arange(-3.,3.001,.2)
        pos=np.stack(np.meshgrid(values,values,values,indexing='ij'),axis=-1).reshape(-1,3)
        pos=pos[np.linalg.norm(pos,axis=1)<3.]
        n=len(pos)
        cls.gas=dict(pos=pos,density=np.ones(n),mass=np.full(n,4*np.pi/3*.12**3),
                     temp=np.full(n,1.e4),xhi=np.full(n,.25),eos=np.zeros(n,bool))

    def test_uniform_medium_has_analytic_columns_at_both_radii(self):
        rng=np.random.default_rng(42)
        directions=rng.normal(size=(40,3))
        directions/=np.linalg.norm(directions,axis=1)[:,None]
        weights=np.arange(1,41,dtype=float)
        weights/=weights.sum()
        scalar,ph,off,_,_=p.integrate_rays(self.gas,np.zeros((40,3)),directions,weights,1.,7.,2.)
        np.testing.assert_allclose(scalar[:,0],[14.,14.],rtol=1.e-12)
        np.testing.assert_allclose(scalar[:,1],[3.5,3.5],rtol=1.e-12)
        np.testing.assert_allclose(np.cumsum(scalar[:,0]),[14.,28.])
        np.testing.assert_allclose(ph.sum(axis=(-2,-1))+off,scalar[:,:2],rtol=1.e-12)

    def test_offset_sources_and_large_steps_are_clipped_at_both_spheres(self):
        gas={**self.gas,'mass':np.full(len(self.gas['mass']),4*np.pi/3*10.**3)}
        origin=np.array([[.3,0,0],[.3,0,0]])
        directions=np.array([[1.,0,0],[-1.,0,0]])
        scalar,*_=p.integrate_rays(gas,origin,directions,np.array([.75,.25]),1.,1.,1.)
        np.testing.assert_allclose(scalar[:,0],[.75*.7+.25*1.3,1.],rtol=1.e-12)

    def test_eos_gas_carries_total_hydrogen_but_no_neutral_column(self):
        gas={**self.gas,'eos':np.ones(len(self.gas['eos']),bool),'xhi':np.zeros(len(self.gas['xhi']))}
        scalar,*_=p.integrate_rays(gas,np.zeros((1,3)),np.array([[1.,0,0]]),np.ones(1),1.,1.,1.)
        np.testing.assert_allclose(scalar[:,0],[1.,1.])
        np.testing.assert_array_equal(scalar[:,1:],0.)

    def test_incomplete_guard_fails(self):
        gas={k:v[:1].copy() for k,v in self.gas.items()}
        gas['pos'][:]=[-2.9,0,0]
        with self.assertRaisesRegex(RuntimeError,'guard'):
            p.integrate_rays(gas,np.array([[.9,0,0]]),np.array([[1.,0,0]]),np.ones(1),1.,1.,1.)


if __name__=='__main__':
    unittest.main()
