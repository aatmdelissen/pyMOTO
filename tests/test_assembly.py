import pytest
import numpy as np
import scipy.sparse as sps
import pymoto as pym
import numpy.testing as npt
from pymoto.modules.assembly import calculate_connectivity_data_manual, calculate_connectivity_data_unique, calculate_expanded_connectivity_data


def fd_testfn(x0, dx, df_an, df_fd):
    npt.assert_allclose(df_an, df_fd, rtol=1e-6, atol=1e-5)


class MatrixSum(pym.Module):
    def __call__(self, A):
        return A.sum()

    def _sensitivity(self, dAsum):
        A = self.get_input_states()
        return pym.DyadicMatrix(np.ones(A.shape[0]), np.ones(A.shape[1]), shape=A.shape) * dAsum


class TestCompressedConnectivityCalculation:
    @pytest.mark.parametrize('conn_fn', [calculate_connectivity_data_manual, calculate_connectivity_data_unique])
    def test_symmetric(self, conn_fn):
        # Define matrix connectivity structure
        conn = np.array([[0, 1, 3],
                         [1, 3, 4],
                         [1, 2, 4]], dtype=int)

        # Reference using scipy
        rows = np.kron(conn, np.ones((1, 3), dtype=int)).ravel()
        cols = np.kron(conn, np.ones((3, 1), dtype=int)).ravel()
        vals = np.arange(3*3*3) + 1  # Add one to prevent zero-entries
        mat_ref = sps.csr_matrix((vals, (rows, cols)))

        # Check our implementation
        indptr, indices, datamap = conn_fn(conn)
        assert all(indptr == mat_ref.indptr)
        assert all(indices == mat_ref.indices)
        data = np.zeros_like(indices, dtype=vals.dtype)
        np.add.at(data, datamap.ravel(), vals)
        npt.assert_allclose(data, mat_ref.data)

        mat = sps.csr_matrix((data, indices, indptr))
        npt.assert_allclose(mat.toarray(), mat_ref.toarray())  # Check entire matrix

    @pytest.mark.parametrize('conn_fn', [calculate_connectivity_data_manual, calculate_connectivity_data_unique])
    def test_asymmetric(self, conn_fn):
        conn_row = np.array([[0, 1, 3],
                             [1, 3, 4],
                             [1, 2, 4]], dtype=int)
        conn_col = np.array([[0, 1, 2, 3],            
                             [2, 3, 4, 5],        
                             [0, 1, 4, 5]], dtype=int) 
        # Reference using scipy
        rows = np.kron(conn_row, np.ones((1, 4), dtype=int)).ravel()
        cols = np.kron(conn_col, np.ones((3, 1), dtype=int)).ravel()
        vals = np.arange(3*3*4) + 1  # Add one to prevent zero-entries
        mat_ref = sps.csr_matrix((vals, (rows, cols)))

        # Check our implementation
        indptr, indices, datamap = conn_fn(conn_row, conn_col)
        assert all(indptr == mat_ref.indptr)  # Check row pointer
        assert all(indices == mat_ref.indices)  # Check column indices
        data = np.zeros_like(indices, dtype=vals.dtype)
        np.add.at(data, datamap.ravel(), vals)
        npt.assert_allclose(data, mat_ref.data)  # Check data values
        
        mat = sps.csr_matrix((data, indices, indptr))
        npt.assert_allclose(mat.toarray(), mat_ref.toarray())  # Check entire matrix

    @pytest.mark.parametrize('ndof1,ndof2', [(1, 1), (2, 2), (3, 3), (2, 3)])
    def test_expanded_connectivity(self, ndof1, ndof2):
        domain = pym.VoxelDomain(2, 3, 4)
        
        # Reference solution
        conn_ndim1 = domain.get_dofconnectivity(ndof=ndof1)
        conn_ndim2 = domain.get_dofconnectivity(ndof=ndof2)
        indptr_ref, indices_ref, datamap_ref = calculate_connectivity_data_manual(conn_ndim1, conn_ndim2)

        # CSR data by node-wise calculations
        indptr_node, indices_node, datamap_node = calculate_connectivity_data_manual(domain.conn)
        indptr, indices, datamap = calculate_expanded_connectivity_data(indptr_node, indices_node, datamap_node, nrow_per_entry=ndof1, ncol_per_entry=ndof2)

        assert all(indptr == indptr_ref)
        assert all(indices == indices_ref)
        assert (datamap == datamap_ref).all()


class TestAssembleGeneral:
    @pytest.mark.parametrize('matrix_type', [sps.csr_matrix, sps.csc_matrix])
    @pytest.mark.parametrize('ndof1', [1, 2])
    @pytest.mark.parametrize('ndof2', [1, 2])
    @pytest.mark.parametrize('reuse_sparsity', [True, False])
    def test_rows_columns(self, matrix_type, ndof1, ndof2, reuse_sparsity):
        """ Check if element rows and columns are implemented correctly """
        domain = pym.VoxelDomain(1, 1)
        elmat = np.arange(4*4*ndof1*ndof2).reshape((4*ndof1, 4*ndof2))

        s_x = pym.Signal('x', state=np.ones(domain.nel))

        # Assemble matrix
        sA = pym.AssembleGeneral(domain, element_matrix=elmat, matrix_type=matrix_type, reuse_sparsity=reuse_sparsity)(s_x)

        npt.assert_allclose(sA.state.toarray(), elmat)

        sAsum = MatrixSum()(sA)
        pym.finite_difference(s_x, sAsum, test_fn=fd_testfn)

    @pytest.mark.parametrize('matrix_type', [sps.csr_matrix, sps.csc_matrix])
    @pytest.mark.parametrize('reuse_sparsity', [True, False])
    def test_bc(self, matrix_type, reuse_sparsity):
        """ Check if element rows and columns are implemented correctly """
        domain = pym.VoxelDomain(3, 3)
        elmat = np.arange(4*4).reshape((4, 4))

        s_x = pym.Signal('x', state=np.ones(domain.nel))

        # Assemble matrix
        bc = np.array([1, 2, 8, 15])
        sA = pym.AssembleGeneral(domain, element_matrix=elmat, bc=bc, bcdiagval=1.5, 
                                 matrix_type=matrix_type, reuse_sparsity=reuse_sparsity)(s_x)
        
        assert isinstance(sA.state, matrix_type)

        # Value on the diagonal, zeros otherwise
        A = sA.state.toarray()
        npt.assert_allclose(A[bc, bc], 1.5)
        A[bc, bc] -= 1.5
        npt.assert_allclose(A[bc, :], 0)
        npt.assert_allclose(A[:, bc], 0)

        sAsum = MatrixSum()(sA)
        pym.finite_difference(s_x, sAsum, test_fn=fd_testfn)

    @pytest.mark.parametrize('nmat, ndof1, ndof2', [(1, 2, 3), (2, 2, 2), (3, 3, 1)])
    def test_matrix_shapes(self, ndof1, ndof2, nmat):
        el_mat = [np.random.rand(ndof1 * 4 * ndof2 * 4).reshape((ndof1 * 4, ndof2 * 4)) for _ in range(nmat)]
        el_mat[-1] = el_mat[-1] + el_mat[-1]*1j  # Make one of the matrices complex
        domain = pym.VoxelDomain(3, 3)
        
        with pym.Network() as fn:
            sx = [pym.Signal('x{i}', np.ones(domain.nel)*3.14*(i+1)) for i in range(nmat)]
            sx[0].state = sx[0].state + 1j*2.0  # Make first one complex
            sA = pym.AssembleGeneral(domain, el_mat)(*sx)
            sAsum = MatrixSum()(sA)

        A = sA.state.toarray()
        assert A.shape == (ndof1 * domain.nnodes, ndof2 * domain.nnodes)

        for i in range(domain.nely):
            mat_chk = np.zeros((ndof1*4, ndof2*4), dtype=np.complex128)
            for j, s in enumerate(sx):
                s.state[:] = 0
                s.state[i] = 3.14*(j+1)
                if j == 0:
                    s.state[i] = s.state[i] + 1j*2.0
                mat_chk += el_mat[j] * s.state[i]
            fn.response()
            A = sA.state.toarray()
            conn1 = domain.get_dofconnectivity(ndof1)[i]
            conn2 = domain.get_dofconnectivity(ndof2)[i]

            npt.assert_allclose(A[conn1, :][:, conn2], mat_chk)

        for s in sx:
            s.state[:] = 0.5
        sx[0].state[:] = 0.5 + 0.5j
        fn.response()
        pym.finite_difference(sx, sAsum, test_fn=fd_testfn)


class TestAssembleStiffness:
    def test_FEA_pure_tensile_2d_one_element(self):
        Lx, Ly, Lz = 0.1, 0.2, 0.3
        domain = pym.VoxelDomain(1, 1, unitx=Lx, unity=Ly, unitz=Lz)
        nodidx_left = domain.get_nodenumber(0, np.arange(domain.nely + 1))
        # Fixed at bottom, roller at the top in y-direction
        nodidx_right = domain.get_nodenumber(domain.nelx, np.arange(domain.nely + 1))
        dofidx_left = np.concatenate([nodidx_left*2, np.array([nodidx_left[0]*2 + 1])])

        E, nu = 210e+9, 0.3

        s_x = pym.Signal('x', state=np.ones(domain.nel))

        # Assemble stiffness matrix
        s_K = pym.AssembleStiffness(domain=domain, bc=dofidx_left, e_modulus=E, poisson_ratio=nu, plane='stress')(s_x)

        F = 1.5
        f = np.zeros(domain.nnodes*2)
        f[nodidx_right * 2] = F/nodidx_right.size
        x = np.linalg.solve(s_K.state.toarray(), f)

        # Bottom y displacement should be zero
        npt.assert_allclose(x[nodidx_right[0]*2+1], 0, atol=1e-10)

        # Analytical axial displacement using stiffness k = EA/L
        ux_chk = F * Lx / (E * Ly * Lz)
        npt.assert_allclose(x[nodidx_right*2], ux_chk, rtol=1e-10)

        # Transverse displacement using Poisson's effect
        e_xx = ux_chk / Lx  # Strain in x-direction
        e_yy = - nu * e_xx
        uy_chk = e_yy * Ly
        npt.assert_allclose(x[nodidx_right[1]*2+1], uy_chk, rtol=1e-10)

        sAsum = MatrixSum()(s_K)
        pym.finite_difference(s_x, sAsum, test_fn=fd_testfn)

        # Calculate strain with module
        s_strain = pym.Strain(domain=domain)(x)
        npt.assert_allclose(s_strain[0], e_xx)
        npt.assert_allclose(s_strain[1], e_yy)
        npt.assert_allclose(s_strain[2], 0, atol=1e-16)  # No shear

        # Calculate stress with module
        s_stress = pym.Stress(domain=domain, e_modulus=E, poisson_ratio=nu, plane='stress')(x)
        # Check with constitutive equation
        from pymoto.modules.assembly import get_D
        D = get_D(E=E, nu=nu, mode='stress')
        npt.assert_allclose(s_stress, D @ s_strain, atol=1e-10)
        # Check with analytical stress
        s_xx = F / (Ly*Lz)
        npt.assert_allclose(s_stress[0], s_xx)
        npt.assert_allclose(s_stress[1], 0, atol=1e-10)
        npt.assert_allclose(s_stress[2], 0, atol=1e-10)

    def test_FEA_pure_tensile_3d_one_element(self):
        """Uniaxial strain in x-direction"""
        Lx, Ly, Lz = 0.1, 0.2, 0.3
        domain = pym.VoxelDomain(1, 1, 1, unitx=Lx, unity=Ly, unitz=Lz)
        nodidx_left = domain.get_nodenumber(*np.meshgrid(0, range(domain.nely + 1), range(domain.nelz + 1))).flatten()
        # Fixed at (0,0,0), roller in z-direction at (0, 1, 0), roller in y-direction at (0, 0, 1)
        nod_00 = domain.get_nodenumber(0, 0, 0)
        nod_10 = domain.get_nodenumber(0, 1, 0)
        nod_01 = domain.get_nodenumber(0, 0, 1)
        dofidx_left = np.concatenate([nodidx_left * 3, 
                                      np.array([nod_00, nod_01]) * 3 + 1, 
                                      np.array([nod_00, nod_10]) * 3 + 2])
        nodidx_right = domain.get_nodenumber(*np.meshgrid(1, range(domain.nely + 1), range(domain.nelz + 1))).flatten()

        E, nu = 210e+9, 0.3

        s_x = pym.Signal('x', state=np.ones(domain.nel))

        # Assemble stiffness matrix
        s_K = pym.AssembleStiffness(domain=domain, bc=dofidx_left, e_modulus=E, poisson_ratio=nu)(s_x)

        F = 1.5e+3
        f = np.zeros(domain.nnodes * 3)
        f[nodidx_right * 3] = F / nodidx_right.size
        x = np.linalg.solve(s_K.state.toarray(), f)

        # y and z displacements at (1, 0, 0) should be zero
        npt.assert_allclose(x[domain.get_nodenumber(1, 0, 0) * 3 + 1], 0, atol=1e-10)
        npt.assert_allclose(x[domain.get_nodenumber(1, 0, 0) * 3 + 2], 0, atol=1e-10)

        # Z displacement at (1, 1, 0) should be zero
        npt.assert_allclose(x[domain.get_nodenumber(1, 1, 0) * 3 + 2], 0, atol=1e-10)

        # Y displacement at (1, 0, 1) should be zero
        npt.assert_allclose(x[domain.get_nodenumber(1, 0, 1) * 3 + 1], 0, atol=1e-10)

        # Analytical axial displacement using stiffness k = EA/L
        ux_chk = F * Lx / (E * Ly * Lz)
        npt.assert_allclose(x[nodidx_right * 3], ux_chk, rtol=1e-10)

        # Transverse displacement using Poisson's effect
        e_xx = ux_chk / Lx  # Strain in x-direction (axial direction)
        e_trans = - nu * e_xx
        uy_chk = e_trans * Ly
        npt.assert_allclose(x[domain.get_nodenumber(1, 1, 0) * 3 + 1], uy_chk, rtol=1e-10)
        npt.assert_allclose(x[domain.get_nodenumber(1, 1, 1) * 3 + 1], uy_chk, rtol=1e-10)

        uz_chk = e_trans * Lz
        npt.assert_allclose(x[domain.get_nodenumber(1, 0, 1) * 3 + 2], uz_chk, rtol=1e-10)
        npt.assert_allclose(x[domain.get_nodenumber(1, 1, 1) * 3 + 2], uz_chk, rtol=1e-10)

        sAsum = MatrixSum()(s_K)
        pym.finite_difference(s_x, sAsum, test_fn=fd_testfn)

        # Check stress & strains
        strain_voigt = pym.Strain(domain, voigt=True)(x)
        npt.assert_allclose(strain_voigt, np.array([e_xx, e_trans, e_trans, 0.0, 0.0, 0.0])[:, None], atol=1e-15)
        strain_tensor = pym.Strain(domain, voigt=False)(x)
        npt.assert_allclose(strain_tensor, np.array([[e_xx, 0.0, 0.0], [0.0, e_trans, 0.0], [0.0, 0.0, e_trans]])[..., None], atol=1e-15)
        stress = pym.Stress(domain, e_modulus=E, poisson_ratio=nu, plane="strain")(x)
        npt.assert_allclose(stress, np.array([F/(Ly*Lz), 0, 0, 0, 0, 0])[:, None], atol=1e-10*np.linalg.norm(stress))

    def test_FEA_pure_shear_2d(self):
        """Pure shear of a single 2D plane-strain element"""
        Lx, Ly, Lz = 0.1, 0.2, 0.3  # m
        domain = pym.VoxelDomain(1, 1, unitx=Lx, unity=Ly, unitz=Lz)
        E, nu = 210e+9, 0.3  # Pa, -
        F = 1.0  # N
        A = Lx * Lz  # m^2
        gamma_ref = 0.1
        G = E / (2 * (1 + nu))  # Shear modulus
        tau_ref = G * gamma_ref  # Shear stress, Pa = N / m^2
        F = tau_ref * A

        bc = domain.get_dofnumber(domain.nodes[:, 0], [0, 1], ndof=2).flatten()
        K = pym.AssembleStiffness(domain, e_modulus=E, poisson_ratio=nu, plane="strain", bc=bc)(np.ones(domain.nel))

        f = np.zeros(domain.nnodes*2)
        f[domain.nodes[:, -1]*2] = 1.0
        f[domain.nodes[[0, -1], -1]*2] = 0.5
        f *= F / np.sum(f)

        u = pym.LinSolve()(K, f)

        # Check stress & strains
        strain_voigt = pym.Strain(domain, voigt=True)(u)
        npt.assert_allclose(strain_voigt, np.array([0, 0, gamma_ref])[..., None], atol=1e-15)
        strain_tensor = pym.Strain(domain, voigt=False)(u)
        npt.assert_allclose(strain_tensor, np.array([[0, gamma_ref/2],[gamma_ref/2, 0]])[..., None], atol=1e-15)
        stress = pym.Stress(domain, e_modulus=E, poisson_ratio=nu, plane="strain")(u)
        npt.assert_allclose(stress, np.array([0, 0, tau_ref])[:, None], atol=1e-10*np.linalg.norm(stress))

    def test_FEA_pure_shear_3d(self):
        """Pure shear of a single 3D element"""
        Lx, Ly, Lz = 0.1, 0.2, 0.3  # m
        domain = pym.VoxelDomain(1, 1, 1, unitx=Lx, unity=Ly, unitz=Lz)
        E, nu = 210e+9, 0.3  # Pa, -
        F = 1.0  # N
        A = Lx * Ly  # m^2
        gamma_xz_ref = 0.1
        gamma_yz_ref = 0.2
        G = E / (2 * (1 + nu))  # Shear modulus
        tau_xz_ref = G * gamma_xz_ref  # Shear stress, Pa = N / m^2
        tau_yz_ref = G * gamma_yz_ref
        Fx = tau_xz_ref * A
        Fy = tau_yz_ref * A

        bc = domain.get_dofnumber(domain.nodes[:, :, 0], [0, 1, 2], ndof=3).flatten()
        K = pym.AssembleStiffness(domain, e_modulus=E, poisson_ratio=nu, plane="strain", bc=bc)(np.ones(domain.nel))

        f = np.zeros(domain.nnodes*3)
        f[domain.nodes[:, :, -1]*3] = Fx/4
        f[domain.nodes[:, :, -1]*3+1] = Fy/4

        u = pym.LinSolve()(K, f)

        # Check stress & strains γ_yz; γ_zx; γ_xy
        strain_voigt = pym.Strain(domain, voigt=True)(u)
        npt.assert_allclose(strain_voigt, np.array([0, 0, 0, gamma_yz_ref, gamma_xz_ref, 0])[..., None], atol=1e-15)
        strain_tensor = pym.Strain(domain, voigt=False)(u)
        npt.assert_allclose(strain_tensor, np.array([[0, 0, gamma_xz_ref/2],[0, 0, gamma_yz_ref/2], [gamma_xz_ref/2, gamma_yz_ref/2, 0]])[..., None], atol=1e-15)
        stress = pym.Stress(domain, e_modulus=E, poisson_ratio=nu, plane="strain")(u)
        npt.assert_allclose(stress, np.array([0, 0, 0, tau_yz_ref, tau_xz_ref, 0])[:, None], atol=1e-10*np.linalg.norm(stress))

        


class TestAssembleMass:
    def test_mass_mat_2d(self):
        N = 1
        Lx, Ly, Lz = 2, 3, 4
        lx, ly, lz = Lx/N, Ly/N, Lz
        domain = pym.VoxelDomain(N, N, unitx=lx, unity=ly, unitz=lz)
        rho = 1.0

        # Hard coded mass element matrix, taken from Cook (eq 11.3-6)
        mel = rho*np.prod(domain.element_size)
        MEhc = mel / 36 * np.array([[4.0, 0.0, 2.0, 0.0, 2.0, 0.0, 1.0, 0.0],
                                    [0.0, 4.0, 0.0, 2.0, 0.0, 2.0, 0.0, 1.0],
                                    [2.0, 0.0, 4.0, 0.0, 1.0, 0.0, 2.0, 0.0],
                                    [0.0, 2.0, 0.0, 4.0, 0.0, 1.0, 0.0, 2.0],
                                    [2.0, 0.0, 1.0, 0.0, 4.0, 0.0, 2.0, 0.0],
                                    [0.0, 2.0, 0.0, 1.0, 0.0, 4.0, 0.0, 2.0],
                                    [1.0, 0.0, 2.0, 0.0, 2.0, 0.0, 4.0, 0.0],
                                    [0.0, 1.0, 0.0, 2.0, 0.0, 2.0, 0.0, 4.0]])

        s_x = pym.Signal('x', state=np.ones(domain.nel))
        s_M = pym.AssembleMass(domain=domain, material_property=rho, ndof=domain.dim)(s_x)

        npt.assert_allclose(s_M.state.toarray(), MEhc)

        sAsum = MatrixSum()(s_M)
        pym.finite_difference(s_x, sAsum, test_fn=fd_testfn)

    def test_capacitance_mat(self):
        N = 1
        Lx, Ly, Lz = 2, 3, 4
        lx, ly, lz = Lx/N, Ly/N, Lz
        domain = pym.VoxelDomain(N, N, unitx=lx, unity=ly, unitz=lz)
        rho = 1.0
        cp = 1.0

        # Hard coded thermal capacity matrix, taken from Cook eq 12.2-4, where it is a 1 dof version of mass element
        cel = cp*rho*np.prod(domain.element_size)
        CEhc = cel / 36 * np.array([[4.0, 2.0, 2.0, 1.0],
                                    [2.0, 4.0, 1.0, 2.0],
                                    [2.0, 1.0, 4.0, 2.0],
                                    [1.0, 2.0, 2.0, 4.0]])

        s_x = pym.Signal('x', state=np.ones(domain.nel))
        s_C = pym.AssembleMass(domain=domain, material_property=rho*cp, ndof=1)(s_x)

        npt.assert_allclose(s_C.state.toarray(), CEhc)

        sAsum = MatrixSum()(s_C)
        pym.finite_difference(s_x, sAsum, test_fn=fd_testfn)

    def test_mass_mat_3d(self):
        N = 1
        Lx, Ly, Lz = 2, 3, 4
        lx, ly, lz = Lx/N, Ly/N, Lz/N
        domain = pym.VoxelDomain(N, N, N, unitx=lx, unity=ly, unitz=lz)
        rho = 1.0
        mel = rho * np.prod(domain.element_size)

        # Hard coded mass element matrix
        MEhc = np.zeros((domain.elemnodes * domain.dim, domain.elemnodes * domain.dim))
        weights = np.array([8.0, 4.0, 2.0, 1.0])
        for n1 in range(domain.elemnodes):
            for n2 in range(domain.elemnodes):
                dist = round(np.sum(abs(np.array(domain.node_numbering[n1]) - np.array(domain.node_numbering[n2]))) / 2)
                MEhc[n1 * domain.dim + np.arange(domain.dim), n2 * domain.dim + np.arange(domain.dim)] = weights[dist]
        MEhc *= mel / 216

        s_x = pym.Signal('x', state=np.ones(domain.nel))
        s_M = pym.AssembleMass(domain=domain, material_property=rho, ndof=domain.dim)(s_x)

        npt.assert_allclose(s_M.state.toarray(), MEhc)

        sAsum = MatrixSum()(s_M)
        pym.finite_difference(s_x, sAsum, test_fn=fd_testfn)


class TestAssemblePoisson:
    def test_conductivity_mat_2d(self):
        N = 1
        Lx, Ly, Lz = 2, 3, 4
        lx, ly, lz = Lx/N, Ly/N, Lz
        domain = pym.VoxelDomain(N, N, unitx=lx, unity=ly, unitz=lz)
        nodidx_left = domain.get_nodenumber(0, np.arange(domain.nely + 1))
        nodidx_right = domain.get_nodenumber(domain.nelx, np.arange(domain.nely + 1))
        kt = 1.0

        s_x = pym.Signal('x', state=np.ones(domain.nel))
        s_KT = pym.AssemblePoisson(domain=domain, bc=nodidx_left, material_property=kt)(s_x)

        q = np.zeros(domain.nnodes)
        Q = 1.0
        q[nodidx_right] = Q / nodidx_right.size

        # check with simple 1D heat conduction through wall Q = -k (dT/dx)
        T_chk = Q*Lx/(kt*Ly*Lz)
        T = np.linalg.solve(s_KT.state.toarray(), q)

        # Check if left boundary has T=0 and right boundary has T=T_chk
        npt.assert_allclose(T[nodidx_left], 0, atol=1e-10)
        npt.assert_allclose(T[nodidx_right], T_chk, rtol=1e-10)

        sAsum = MatrixSum()(s_KT)
        pym.finite_difference(s_x, sAsum, test_fn=fd_testfn)

    def test_conductivity_mat_3d(self):
        N = 1
        Lx, Ly, Lz = 2, 3, 4
        lx, ly, lz = Lx / N, Ly / N, Lz / N
        domain = pym.VoxelDomain(N, N, N, unitx=lx, unity=ly, unitz=lz)
        nodidx_left = domain.get_nodenumber(*np.meshgrid(0, range(domain.nely + 1), range(domain.nelz + 1))).flatten()
        nodidx_right = domain.nodes[-1, :, :].flatten()
        kt = 1.0

        s_x = pym.Signal('x', state=np.ones(domain.nel))
        s_KT = pym.AssemblePoisson(domain=domain, bc=nodidx_left, material_property=kt)(s_x)

        q = np.zeros(domain.nnodes)
        Q = 1.0
        q[nodidx_right] = Q / nodidx_right.size

        # check with simple 1D heat conduction through wall
        T_chk = Q * Lx / (kt * Ly * Lz)
        T = np.linalg.solve(s_KT.state.toarray(), q)

        # Check if left boundary has T=0 and right boundary has T=T_chk
        npt.assert_allclose(T[nodidx_left], 0, atol=1e-10)
        npt.assert_allclose(T[nodidx_right], T_chk, rtol=1e-10)

        sAsum = MatrixSum()(s_KT)
        pym.finite_difference(s_x, sAsum, test_fn=fd_testfn)


if __name__ == '__main__':
    pytest.main([__file__])