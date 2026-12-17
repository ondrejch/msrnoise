"""Math regression checks; runnable with stdlib unittest or pytest."""
import unittest
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from msrnoise import analytical, detector, mesh, noise, operators, reference, spectra, transport
MED=dict(D=1.,v=2.2e5,sigma_a=.01,nu_sigma_f=.01,u=0.)
PRE=[{'beta':.0064,'lambda':.0784}]
SIX=[dict(beta=b,**{'lambda':l}) for b,l in zip(
    [.000215,.001424,.001274,.002568,.000748,.000273],
    [.0124,.0305,.111,.301,1.14,3.01])]
def nc(amplitude=1e-10):
    return {'frequency':dict(unit='rad/s',min=1e-4,max=1e3,n_points=61,spacing='log'),
            'perturbation':dict(type='sigma_a_modulation',delta_sigma_a=amplitude)}

class NumericalReviewTests(unittest.TestCase):
    def test_uniform_transfer_and_backward_error(self):
        m=mesh.slab_1d(100.,64)
        r=noise.solve_noise_sweep(m,MED,PRE,nc(),reference.static_flux(m,MED))
        exact=analytical.g_uniform_1g(r['omega'],1.,MED['v'],.01,PRE)
        np.testing.assert_allclose(r['transfer_phi'],np.broadcast_to(exact[:,None],(61,64)),rtol=1e-8)
        self.assertLess(r['backward_error'].max(),1e-12)
        self.assertLess(r['max_relative_flux_amplitude'],.01)

    def test_zero_and_signed_amplitude(self):
        m=mesh.slab_1d(100.,4); phi=reference.static_flux(m,MED)
        z=noise.solve_noise_sweep(m,MED,[],nc(0.),phi)
        r=noise.solve_noise_sweep(m,MED,[],nc(-1e-10),phi)
        self.assertTrue(np.all(z['delta_phi']==0))
        np.testing.assert_allclose(z['transfer_phi'],r['transfer_phi'])
        np.testing.assert_allclose(r['delta_phi'],-1e-10*z['transfer_phi'])

    def test_full_block_schur_equivalence_six_families(self):
        m=mesh.slab_1d(100.,11); rhs=np.linspace(-1.,-2.,m.n_cells)
        for w in [.001,.1,10.,1e3]:
            a=operators.noise_block(m,MED,SIX,w)
            x=spsolve(a,np.r_[rhs,np.zeros(6*m.n_cells)])
            red=spsolve(operators.noise_operator_reduced(m,MED,SIX,w),rhs)
            np.testing.assert_allclose(x[:m.n_cells],red,rtol=1e-8)

    def test_repeated_precursor_object(self):
        m=mesh.slab_1d(1.,2); p={'beta':.003,'lambda':.1}
        a=operators.noise_block(m,MED,[p,p],1.).toarray()
        np.testing.assert_array_equal(a[2:4,4:6],np.zeros((2,2)))

    def test_static_rejects_higher_mode(self):
        m=mesh.slab_1d(100.,64)
        nf=.01+4*(64/100)**2*np.sin(np.pi/(2*64))**2
        with self.assertRaisesRegex(ValueError,'fundamental'):
            reference.static_flux(m,dict(MED,nu_sigma_f=nf))

    def test_static_positive_volume_normalization(self):
        m=mesh.Mesh1D(np.array([.5,2.,4.5]),np.array([1.,2.,3.]),6.)
        phi=reference.static_flux(m,MED,power=7.)
        self.assertTrue(np.all(phi>0))
        self.assertAlmostEqual(np.dot(m.cell_volumes,.01*phi),7.)

    def test_flow_rejected(self):
        with self.assertRaisesRegex(ValueError,'u=0'):
            operators.noise_block(mesh.slab_1d(1.,2),dict(MED,u=1.),PRE,1.)

    def test_beta_sum_rejected(self):
        with self.assertRaises(ValueError):
            operators.check_precursors([{'beta':.5,'lambda':.1}]*2)

    def test_dc_and_conjugacy(self):
        with self.assertRaises(ValueError):
            analytical.g_uniform_1g([0.],1.,MED['v'],.01,PRE)
        w=np.geomspace(1e-8,1e5,10)
        np.testing.assert_allclose(analytical.g_uniform_1g(-w,1.,MED['v'],.01,SIX),
            analytical.g_uniform_1g(w,1.,MED['v'],.01,SIX).conj())

    def test_low_frequency_asymptote(self):
        w=1e-18
        expected=-1/(1j*w*(1/MED['v']+.01*sum(p['beta']/p['lambda'] for p in SIX)))
        np.testing.assert_allclose(analytical.g_uniform_1g(w,1.,MED['v'],.01,SIX),expected,rtol=1e-14)

    def test_sparse_conservation_and_volume_adjoint(self):
        m=mesh.Mesh1D(np.array([.5,2.,4.5]),np.array([1.,2.,3.]),6.)
        l=mesh.laplacian_reflecting(m,2.)
        np.testing.assert_allclose(l@np.ones(3),0.,atol=1e-15)
        np.testing.assert_allclose(m.cell_volumes@l,0.,atol=1e-15)
        vl=sp.diags(m.cell_volumes)@l
        np.testing.assert_allclose(vl.toarray(),vl.toarray().T)
        self.assertLessEqual(np.linalg.eigvalsh(vl.toarray()).max(),1e-14)

    def test_linear_storage(self):
        m=mesh.slab_1d(100.,100000)
        self.assertEqual(mesh.laplacian_reflecting(m,1.).nnz,3*m.n_cells-2)

    def test_volume_detector(self):
        m=mesh.Mesh1D(np.array([.5,2.]),np.array([1.,2.]),3.)
        self.assertAlmostEqual(detector.project({'type':'uniform'},np.array([0.,3.]),m),2.)

    def test_spatial_diffusion_second_order(self):
        errors=[]
        for n in [20,40,80,160]:
            m=mesh.slab_1d(100.,n); v=np.cos(np.pi*m.cell_centers/100)
            measured=np.dot(v,mesh.laplacian_reflecting(m,1.)@v)/np.dot(v,v)
            errors.append(abs(measured/(-(np.pi/100)**2)-1))
        self.assertTrue(np.all(np.log2(np.array(errors[:-1])/errors[1:])>1.99))

    def test_spatial_noise_mode(self):
        m=mesh.slab_1d(100.,50); j,w=3,1.
        q=np.cos(j*np.pi*m.cell_centers/m.length)
        b2=4/m.cell_widths[0]**2*np.sin(j*np.pi/(2*m.n_cells))**2
        kinetic=1j*w*(1/MED['v']+.01*sum(p['beta']/(p['lambda']+1j*w) for p in PRE))
        np.testing.assert_allclose(spsolve(operators.noise_operator_reduced(m,MED,PRE,w),q),q/(b2+kinetic),rtol=1e-11)

    def test_input_guards(self):
        for bad in [dict(min=2.,max=1.,n_points=10,spacing='log'),dict(min=1.,max=2.,n_points=10,spacing='bad')]:
            with self.assertRaises(ValueError): noise.frequency_grid(bad)
        with self.assertRaises(ValueError): mesh.slab_1d(1.,2.5)

    def test_electronics(self):
        h=detector.electronics_response(np.array([0.,2.]),2.,.5,.2)
        self.assertAlmostEqual(h[0],2.)
        self.assertAlmostEqual(abs(h[1]),np.sqrt(2.))
        self.assertAlmostEqual(np.angle(h[1]),-.4-np.pi/4)

    def test_loop_magnitude_and_phase(self):
        h=transport.loop_transfer(.2,.1,3.,.8)
        self.assertAlmostEqual(abs(h),.8*np.exp(-.3))
        self.assertAlmostEqual(np.angle(h),-.6)

    def test_transport_first_order(self):
        for tau in [None,0.,8.]:
            for w in [0.,.7]:
                errors=[]
                for n in [20,40,80,160]:
                    m=mesh.slab_1d(100.,n)
                    x=transport.solve_precursor(m,20.,.08,w,1.+.3j,tau)
                    exact=transport.uniform_source_exact(m,20.,.08,w,1.+.3j,tau)['cell_average']
                    errors.append(np.linalg.norm(x-exact)/np.linalg.norm(exact))
                if tau==0.: self.assertLess(max(errors),1e-12)
                else: self.assertTrue(np.all(np.log2(np.array(errors[:-1])/errors[1:])>.85))

    def test_transport_balance(self):
        m=mesh.Mesh1D(np.array([.5,2.,4.5]),np.array([1.,2.,3.]),6.)
        u,lam,w,tau,inlet=2.,.1,.7,3.,.4+.2j
        q=np.array([1.,2.,3.]); c=transport.solve_precursor(m,u,lam,w,q,tau,.8,inlet)
        cin=transport.loop_transfer(w,lam,tau,.8)*c[-1]+inlet
        lhs=(lam+1j*w)*np.dot(m.cell_volumes,c)+u*(c[-1]-cin)
        np.testing.assert_allclose(lhs,np.dot(m.cell_volumes,q),rtol=1e-13)

    def test_exact_boundary(self):
        r=transport.uniform_source_exact(mesh.slab_1d(100.,10),20.,.08,.7,1.,8.,.6,.2j)
        np.testing.assert_allclose(r['inlet'],transport.loop_transfer(.7,.08,8.,.6)*r['outlet']+.2j)

    def test_open_and_lost_return(self):
        m=mesh.slab_1d(20.,40)
        a=transport.solve_precursor(m,10.,.1,1.,1.,None)
        b=transport.solve_precursor(m,10.,.1,1.,1.,1000.)
        c=transport.solve_precursor(m,10.,.1,1.,1.,0.,0.)
        np.testing.assert_allclose(a,b,atol=1e-14)
        np.testing.assert_allclose(a,c,atol=1e-14)

    def test_one_cell_transport(self):
        m=mesh.slab_1d(10.,1)
        np.testing.assert_allclose(transport.solve_precursor(m,2.,.1,0.,1.,0.),[10.])
        with self.assertRaises(ValueError): transport.solve_precursor(m,-1.,.1,1.,1.)

    def test_csd_correlation_and_phase(self):
        theta=.4; k=np.array([[[1.],[np.exp(-1j*theta)]]])
        s=spectra.propagate_csd(k,np.array([[[2.]]]))
        self.assertAlmostEqual(np.angle(s[0,0,1]),theta)
        np.testing.assert_allclose(np.linalg.eigvalsh(s[0]),[0.,4.],atol=1e-14)
        np.testing.assert_allclose(spectra.propagate_csd(np.ones((1,1,2)),np.array([[[1.,-1.],[-1.,1.]]])),0.,atol=1e-14)

    def test_invalid_csd(self):
        for s in [np.array([[[1.,2.],[2.,1.]]]),np.array([[[1.,1j],[1j,1.]]])]:
            with self.assertRaises(ValueError): spectra.propagate_csd(np.ones((1,1,2)),s)

if __name__=='__main__': unittest.main(verbosity=2)
