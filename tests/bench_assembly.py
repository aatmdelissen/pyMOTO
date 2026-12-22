# import pytest
import numpy as np
import pymoto as pym
import time
try:
    import psutil
    has_psutil = True
except ImportError:
    has_psutil = False


def setup_2d_domain(n):
    domain = pym.VoxelDomain(n, n)
    idx_bc = domain.get_dofnumber(domain.nodes[:, 0], ndof=2)
    idx_f = domain.get_dofnumber(domain.nodes[0, -1], 1, ndof=1)
    return domain, idx_bc, idx_f


def setup_3d_domain(n):
    domain = pym.VoxelDomain(n, n, n)
    idx_bc = domain.get_dofnumber(domain.nodes[:, 0, :], ndof=2)
    idx_f = domain.get_dofnumber(domain.nodes[0, -1, 0], 1, ndof=1)
    return domain, idx_bc, idx_f


def setup_matrix_solver(x, domain, idx_bc, idx_f, w=0.0, eta=0.0, xmin=1e-9, **kwargs):
    f = np.zeros(domain.nnodes*domain.dim)
    f[idx_f] = 1.0

    xfilt = pym.FilterConv(domain, radius=3)(x)
    xsimp = pym.MathExpression(f'{xmin} + {1-xmin}*inp0^3')(xfilt)
    K = pym.AssembleStiffness(domain=domain, bc=idx_bc, **kwargs)(xsimp)
    mats = [1, K]

    if eta != 0:
        # Damping stiffness with other interpolation to ensure there is no linear dependency
        Kdamp = pym.AssembleStiffness(domain=domain, bc=idx_bc, bcdiagval=0, **kwargs)(xfilt)
        mats = [*mats, 1j*eta, Kdamp]

    if w != 0:
        M = pym.AssembleMass(domain, ndof=domain.dim, bc=idx_bc, **kwargs)(xfilt)
        mats = [*mats, -w**2, M]
    
    return pym.AddMatrix()(*mats)

def setup_matrix_multi(x, domain, idx_bc, idx_f, w=0.0, eta=0.0, xmin=1e-9, **kwargs):
    f = np.zeros(domain.nnodes*domain.dim)
    f[idx_f] = 1.0

    dummy_domain = pym.VoxelDomain(1, 1, 1 if domain.nelz > 0 else 0)

    xfilt = pym.FilterConv(domain, radius=3)(x)
    xsimp = pym.MathExpression(f'{xmin} + {1-xmin}*inp0^3')(xfilt)
    
    inps = [xsimp]
    elmat = [pym.AssembleStiffness(dummy_domain).elmat[0]]
    if eta != 0:
        # Damping stiffness with other interpolation to ensure there is no linear dependency
        elmat.append(1j*eta*pym.AssembleStiffness(dummy_domain).elmat[0])
        inps.append(xfilt)

    if w != 0:
        elmat.append(- w**2 * pym.AssembleMass(dummy_domain, ndof=domain.dim).elmat[0])
        inps.append(xfilt)

    return pym.AssembleGeneral(domain, elmat, bc=idx_bc, **kwargs)(*inps)


def humanbytes(B):
    """Return the given bytes as a human friendly KB, MB, GB, or TB string.
    Source - https://stackoverflow.com/a/31631711
    Posted by whereisalext, modified by community. See post 'Timeline' for change history
    Retrieved 2026-12-22, License - CC BY-SA 4.0
    """
    B = float(B)
    KB = float(1024)
    MB = float(KB ** 2) # 1,048,576
    GB = float(KB ** 3) # 1,073,741,824
    TB = float(KB ** 4) # 1,099,511,627,776

    if B < KB:
        return '{0} {1}'.format(B,'Bytes' if 0 == B > 1 else 'Byte')
    elif KB <= B < MB:
        return '{0:.2f} KB'.format(B / KB)
    elif MB <= B < GB:
        return '{0:.2f} MB'.format(B / MB)
    elif GB <= B < TB:
        return '{0:.2f} GB'.format(B / GB)
    elif TB <= B:
        return '{0:.2f} TB'.format(B / TB)


def test_assembly(n=40, w=0., eta=0.):
    np.random.seed(0)
    p = psutil.Process() if has_psutil else None

    domain, idx_bc, idx_f = setup_3d_domain(n)

    # Generate random design
    sx = pym.Signal('x', np.random.rand(domain.nel))

    print(f"N = {n}, sparsity_method = {pym.AssembleGeneral.sparsity_method}")
    # Setup network
    start = time.perf_counter()
    with pym.Network() as fn:
        _su = setup_matrix_solver(sx, domain, idx_bc, idx_f, w=w, eta=eta, reuse_sparsity=True)
        # _su = setup_matrix_multi(sx, domain, idx_bc, idx_f, w=w, eta=eta, reuse_sparsity=True)
    elapsed = time.perf_counter() - start
    peak_mem = humanbytes(p.memory_info().peak_wset) if has_psutil else 'N/A'
    rss_mem = humanbytes(p.memory_info().rss) if has_psutil else 'N/A'
    print(f"Network initialization, SETUP -- Elapsed time: {elapsed:0.4f} seconds; peak memory = {peak_mem}, rss = {rss_mem}")
    
    # Run many solves with different initial values, keep between 0 and 1
    move = 0.2
    n_test = 10
    timings = np.zeros(n_test)
    start = time.perf_counter()
    for i in range(n_test):
        i_start = time.perf_counter()
        sx.state = np.clip(sx.state + move*(np.random.rand(domain.nel) - 0.5), 0, 1)
        fn.response()
        timings[i] = time.perf_counter() - i_start
        # print(f"Response {i} -- Elapsed time: {i_elapsed:0.4f} seconds")

    elapsed = time.perf_counter() - start
    peak_mem = humanbytes(p.memory_info().peak_wset) if has_psutil else 'N/A'
    rss_mem = humanbytes(p.memory_info().rss) if has_psutil else 'N/A'
    print(f"Responses ({n_test}x) -- Elapsed time: {np.average(timings):0.4f}s average, {np.median(timings):0.4f}s median; peak memory = {peak_mem}, rss = {rss_mem}")


if __name__ == "__main__":
    test_assembly()
