"""
Accuracy of the rational fit for the Gaussian range E(rs, zeta) of the correlation factor (Table S5).

E is defined by the condition that, with D = 0, the correlation factor applied to the LSD exchange
hole reproduces eps_xc^LSD with a normalized XC hole. calc_E_exact solves this condition numerically.

  python bench_exactE.py ranges                 relative error of the fit by rs range and zeta
  python bench_exactE.py energies [NAME ...]    energies of Tables 2/3 with the numerical solution
                                                (CFLAMBD as usual; output in ./diagnostics_exactE)
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as onp
import CFXm_jax as CF
from CFXm_jax import (np, jit, lax, vmap, calc_A, calc_B, calc_E_fit, single_moments_JX_E,
                      _C_F, _X_MIN, _X_HI)

_CX_LSD     = float(0.75*(6.0/onp.pi)**(1.0/3.0))                      # eps_x^sigma = -CX rho^(1/3)
_EPS_UP_LSD = float(_CX_LSD*(3.0*onp.pi**2)**(2.0/3.0)/(2.0*onp.pi))   # 1.417411181, density-free


def _x0_lsd():
    """x0 = a*b of the LSD Becke-Roussel hole, by numpy bisection on the SAME F(x) that
    _solve_x inverts.  Kept in numpy so module import stays free of a jit compile."""
    F = lambda x: _C_F*(onp.exp(x/3.0)/x)*(1.0 - onp.exp(-x) - 0.5*x*onp.exp(-x))
    lo, hi = _X_MIN, _X_HI
    for _ in range(200):
        mid = 0.5*(lo + hi)
        if F(mid) < _EPS_UP_LSD:
            lo = mid
        else:
            hi = mid
    return 0.5*(lo + hi)


_X0_LSD = _x0_lsd()                                                      # 1.104302349779
_BL_LSD = float((3.0*onp.pi*_X0_LSD**3*onp.exp(-_X0_LSD)/8.0)**(1.0/3.0))  # b*kf  = 0.807143780
_AL_LSD = float(_X0_LSD/_BL_LSD)                                           # a/kf  = 1.368160640
_CL_LSD = float(3.0*onp.pi*_AL_LSD**3/8.0)                                 # c/rho = 3.017118841

## PW92 (Perdew-Wang 1992) uniform-gas correlation -- the LSD anchor of cycle 1.
_PW92_0 = (0.031091, 0.21370,  7.5957, 3.5876, 1.6382, 0.49294)   # eps_c(rs, zeta=0)
_PW92_1 = (0.015545, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517)   # eps_c(rs, zeta=1)
_PW92_A = (0.016887, 0.11125, 10.3570, 3.6231, 0.88026, 0.49671)  # -alpha_c(rs)
_FDD0   = float(4.0/(9.0*(2.0**(1.0/3.0) - 1.0)))                 # f''(0) = 1.7099210, exact form

## Bisection bracket, established from the CONDITION (not from calc_E_fit's range): the exact E
## runs 2.3e-5 (rs = 1e-8) to 1.03 (rs = 1e4), and the residual is >0 at E = 1e-9 and <0 at
## E = 20 over the whole (rs, zeta) domain.  RHO_MIN = 1e-10 caps
## rs at ~620 (E ~ 0.9), so the bracket has ~4 decades of margin at both ends.
_E_LO, _E_HI = 1.0e-9, 20.0
_E_BISECT_N  = 32      # log-space -> |dE|/E ~ ln(2e10)/2^32 ~ 5.5e-9; the LSD eps_xc moves
                       # by 5e-5 Ha/particle per 1e-3 relative change in E, so this is 5e-10.


def _pw92_G(rs, p):
    """Perdew-Wang 1992 Eq. (10) interpolation form."""
    A, a1, b1, b2, b3, b4 = p
    srs = np.sqrt(rs)
    den = 2.0*A*(b1*srs + b2*rs + b3*rs*srs + b4*rs*rs)
    return -2.0*A*(1.0 + a1*rs)*np.log1p(1.0/den)


@jit
def eps_xc_LSD(rs, zeta):
    """eps_XC^LSD per particle = LDA exchange + PW92 correlation.  The LSD target."""
    z  = np.clip(zeta, -1.0, 1.0)
    t  = 0.5*(1.0 + z);  s = 0.5*(1.0 - z)
    rho = 3.0/(4.0*np.pi*rs**3)
    ex = -_CX_LSD*rho**(1.0/3.0)*(t**(4.0/3.0) + s**(4.0/3.0))
    e0 = _pw92_G(rs, _PW92_0);  e1 = _pw92_G(rs, _PW92_1);  ac = -_pw92_G(rs, _PW92_A)
    f  = ((1.0 + z)**(4.0/3.0) + (1.0 - z)**(4.0/3.0) - 2.0)/(2.0**(4.0/3.0) - 2.0)
    z4 = z**4
    ec = e0 + ac*f/_FDD0*(1.0 - z4) + (e1 - e0)*f*z4
    return ex + ec


@jit
def _cycle1_resid(E, rs, zeta, A, B):
    """Residual of the LSD condition, with C already eliminated by the normalization
    condition.  Monotone DECREASING through its (unique) root in the bracket."""
    t = 0.5*(1.0 + zeta);  s = 0.5*(1.0 - zeta)
    one = 0.0*E                                   # keep (a,b,c) the same shape as E under vmap
    m_up = np.asarray(single_moments_JX_E(
        (E/t**(2.0/3.0), _AL_LSD + one, _BL_LSD + one, _CL_LSD + one)))
    m_dn = np.asarray(single_moments_JX_E(
        (E/s**(2.0/3.0), _AL_LSD + one, _BL_LSD + one, _CL_LSD + one)))
    afu = np.asarray([t**(4./3.), t, t**(2./3.), t**(1./3.), 0.*t + 1., t**(-1./3.)])
    afd = np.asarray([s**(4./3.), s, s**(2./3.), s**(1./3.), 0.*s + 1., s**(-1./3.)])
    m1, m2, m3, m4, m5, m6 = m_up*afu + m_dn*afd
    rho = 3.0/(4.0*np.pi*rs**3)
    tgt = eps_xc_LSD(rs, zeta)*(3.0*np.pi**2*rho)**(2.0/3.0)/(2.0*np.pi*rho)
    return A*(m1 - m2*m3/m4) + B*(m2 - m3*m3/m4) - 0.75*np.pi*(m3/m4) - tgt


@jit
def calc_E_exact(rs, zeta):
    """EXACT LSD E: solve the Eq.-45+47 condition instead of fitting it. Differentiable
    via lax.custom_root (implicit function theorem), scalar-in (vmapped per grid point)."""
    z = np.clip(zeta, -1.0 + 1e-14, 1.0 - 1e-14)     # (1-zeta)^(4/3) must stay real
    A = calc_A(rs, z);  B = calc_B(rs, z)
    f = lambda E: _cycle1_resid(E, rs, z, A, B)
    lo0 = onp.log(_E_LO);  hi0 = onp.log(_E_HI)
    def solve(f, E0):
        def body(_, lohi):
            lo, hi = lohi
            mid = 0.5*(lo + hi)
            below = f(np.exp(mid)) < 0.0             # residual decreasing -> root is BELOW mid
            return (np.where(below, lo, mid), np.where(below, mid, hi))
        lo, hi = lax.fori_loop(0, _E_BISECT_N, body, (lo0 + 0.0*rs, hi0 + 0.0*rs))
        return np.exp(0.5*(lo + hi))
    tangent_solve = lambda g, y: y / g(1.0)          # scalar IFT: dE = dresid / (dresid/dE)
    return lax.custom_root(f, np.exp(0.5*(lo0 + hi0)) + 0.0*rs, solve, tangent_solve)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "ranges":
        fit, ex = vmap(calc_E_fit), vmap(calc_E_exact)
        for lo, hi in ((0.01, 0.1), (0.1, 0.3), (0.3, 10.0), (10.0, 100.0)):
            for z in (0.0, 0.25, 0.5, 0.75, 1.0):
                rs = onp.logspace(onp.log10(lo), onp.log10(hi), 400); zz = onp.full_like(rs, z)
                e = onp.asarray(ex(rs, zz)); r = abs(onp.asarray(fit(rs, zz)) / e - 1.0)
                print(f"rs {lo:g}-{hi:g}  zeta {z:.2f}  max {100*r.max():.2f} %  mean {100*r.mean():.2f} %")
    elif mode == "energies":
        CF.calc_E_fit = calc_E_exact              # used by get_exc_CF; set before the first traced call
        os.environ.setdefault("CFOUT", os.path.join(HERE, "diagnostics_exactE"))
        import bench_diagnostics as D
        D.cmd_energies(sys.argv[2:], D.Budget(None))
    else:
        sys.exit(__doc__)
