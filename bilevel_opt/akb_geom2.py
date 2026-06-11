import math
import numpy as np
from dataclasses import dataclass
from scipy.optimize import brentq, minimize_scalar
from typing import Optional, Dict, Any, List, Tuple, Callable, Literal


Q_MIN = 1e-3
DENOM_TAU = 1e-6

MRAD = 1e-3
EPS  = 1e-20
EPS_SEG = 0
INTERV_SPACE = 0

# -----------------------
# Hyperbola (for slope/alpha)
# -----------------------
def c_h_array(p, q, theta):
    v = p*p + q*q - 2.0*p*q*np.cos(2.0*theta)
    v[v<EPS] = EPS
    return np.sqrt(v)/2
    
def c_h(p, q, theta):
    v = p*p + q*q - 2.0*p*q*np.cos(2.0*theta)
    return np.sqrt(v)/2

def a_h(p, q):
    return 0.5*(p - q)

def b_h_array(p, q, theta):
    c = c_h(p, q, theta)
    a = a_h(p, q)
    v = c*c - a*a
    # v[v<EPS] = EPS
    return np.sqrt(v)

def b_h(p, q, theta):
    c = c_h(p, q, theta)
    a = a_h(p, q)
    return np.sqrt(c*c - a*a)

def x0_h(p, q, c):
    return (p*p - q*q)/(4.0*c)

def x1_h(l, p, q, c):
    return x0_h(p, q, c) + 0.5*l

def slope_h(l, p, q, theta):
    c = c_h(p, q, theta)
    a = a_h(p, q); b = b_h(p, q, theta)

    x1 = x1_h(l, p, q, c)
    z = x1*x1/(a*a) - 1.0

    return - b * x1 / (a*a * np.sqrt(z))

def alpha_h(l, p, q, theta):
    c = c_h(p, q, theta)
    a = a_h(p, q) 
    b = b_h(p, q, theta)
    x1 = x1_h(l, p, q, c)
    z = x1*x1/(a*a) - 1.0
    num = - b*np.sqrt(z)
    den = x1 - c
    return np.arctan2(num, den)

# -----------------------
# Hyperbola radial p_h(α) for clearance (uses c with "+")
# -----------------------
def e_h(p, q, theta):
    a = 0.5*(p - q)
    c = np.sqrt(p*p + q*q - 2.0*p*q*np.cos(2.0*theta))/2
    e = c / a
    return e

def ph_h(alpha, p, q, theta):
    a = 0.5*(p - q)
    c = np.sqrt(p*p + q*q - 2.0*p*q*np.cos(2.0*theta))/2
    e = c / a
    return a*(e*e - 1.0) / (1.0 - e*np.cos(alpha))

def qh_h(ph,p,q):
    ah=(p-q)/2
    return np.abs(ph-2*ah)

# -----------------------
# Ellipse
# -----------------------
def pe_e(alpha, c, e):
    return c*(1.0 - e*e) / (e*(1.0 - e*np.cos(alpha)))

def slope_e(alpha, e):
    s = np.sin(alpha)
    return (e - np.cos(alpha)) / s

def xy_e(alpha, c, e):
    pe = pe_e(alpha, c, e)
    return pe*np.cos(alpha), pe*np.sin(alpha)

def chord_len(alpha0, alpha1, c, e):
    x0, y0 = xy_e(alpha0, c, e)
    x1, y1 = xy_e(alpha1, c, e)
    return float(np.hypot(x1-x0, y1-y0))

def q_from_pe(pe, a):
    return 2.0*a - pe

# ---- arccos -> cosine-law argument (monotone proxy) ----
def coslaw_arg(q0, q1, L):
    den = 2.0*q0*q1
    return float(np.clip((q0*q0 + q1*q1 - L*L)/den, -1.0, 1.0))

# -----------------------
# L*  (exact via Brent)  and  fast approximation
# -----------------------
def L_star(p, q, theta, m_tol=2*MRAD, L_lo=1e-4, L_hi=1.0):
    def f(L):
        return abs(slope_h(+0.5*L, p, q, theta) - slope_h(-0.5*L, p, q, theta)) - m_tol
    lo, hi = L_lo, L_hi
    f_lo, f_hi = f(lo), f(hi)
    k = 0
    while f_lo*f_hi > 0.0 and k < 20:
        hi *= 2.0
        f_hi = f(hi); k += 1
        if hi > 10.0: break
    if f_lo*f_hi > 0.0:
        return L_lo
    return float(brentq(f, lo, hi, maxiter=300))

def L_star_approx(p, q, theta, m_tol=2*MRAD):
    c = c_h(p, q, theta)
    a = a_h(p, q); b = b_h(p, q, theta)
    x0 = x0_h(p, q, c)
    denom = a*b
    core  = x0*x0 - a*a
    return float(m_tol * (core**1.5) / denom)

# -----------------------
# Numerical utilities
# -----------------------
def clamp_tiny_negative_to_zero(x: float, scale: float, tol: float = 1e-14) -> float:
    return 0.0 if (x < 0.0 and -x <= tol * scale) else x

def stable_quadratic_roots(a: float, b: float, c: float) -> Tuple[float, float]:
    # Find stable roots of ax^2 + bx + c = 0
    if a == 0.0:
        x = -c / b if b != 0.0 else np.nan
        return (x, x)
    disc = b*b - 4.0*a*c
    scale = max(1.0, b*b, 4.0*abs(a)*abs(c))
    disc = clamp_tiny_negative_to_zero(disc, scale)
    if disc < 0.0:
        return (np.nan, np.nan)
    sd = np.sqrt(disc)
    # Classical stable method
    q = -0.5 * (b + np.copysign(sd, b))
    r1 = q / a
    r2 = c / q if q != 0.0 else r1
    return (min(r1, r2), max(r1, r2))

def cheb_nodes(lo: float, hi: float, n: int, include_ends: bool = True) -> np.ndarray:
    xs = np.cos((2*np.arange(n)+1)/(2*n)*np.pi)
    grid = (hi+lo)/2.0 + (hi-lo)/2.0 * xs
    if include_ends:
        grid = np.concatenate(([lo], grid, [hi]))
    return np.clip(grid, lo, hi)

def cheb_nodes_union(U, N, include_ends=True):
    """Distribute ~N Chebyshev points over the union U according to segment lengths, using cheb_nodes within each segment."""

    # U = _as_union(U)
    if not U or N <= 0:
        return np.array([], dtype=float)
    lens = np.array([b - a for (a, b) in U], float)
    L = float(lens.sum())
    if L <= 0 or not np.isfinite(L):
        return np.array([], dtype=float)
    n = np.maximum(1, np.round(N * lens / L).astype(int))
    while n.sum() < N:
        i = int(np.argmax(lens / (n + 1)))
        n[i] += 1
    while n.sum() > N:
        i = int(np.argmax(n))
        if n[i] > 1: n[i] -= 1
        else: break
    xs = []
    for (a, b), ni in zip(U, n):
        if ni == 1: xs.append(0.5*(a+b))
        else:       xs.extend(cheb_nodes(a, b, ni, include_ends=include_ends))
    xs = sorted(set(float(x) for x in xs))
    return np.array(xs, dtype=float)

def brent_min_1d(f: Callable[[float], float], lo: float, hi: float, xatol: float = 1e-6) -> Tuple[float,float]:
    # Dependency-free implementation could use scipy.optimize.minimize_scalar; here provide an endpoint fallback
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi - lo <= xatol:
        fl, fh = f(lo), f(hi)
        return (lo, fl) if fl <= fh else (hi, fh)
    res = minimize_scalar(f, bounds=(lo,hi), method="bounded", options={"xatol": xatol})
    return float(res.x), float(res.fun)
    # except Exception:
    #     # Simple ternary fallback
    #     a, b = lo, hi
    #     fa, fb = f(a), f(b)
    #     for _ in range(60):
    #         m1 = a + (b-a)/3.0
    #         m2 = b - (b-a)/3.0
    #         f1, f2 = f(m1), f(m2)
    #         if f1 < f2:
    #             b, fb = m2, f2
    #         else:
    #             a, fa = m1, f1
    #         if b - a < xatol: break
    #     xm = 0.5*(a+b); fm = f(xm)
    #     return (xm, fm)

def brent_min_1d_multi(f, lo, hi, xatol, n_grid=41, top_k=2):
    """
    Multi-start, multiple‑bracket local refinement on [lo,hi]; return at most top_k candidate minima (x,f) sorted by f.
    Steps:
      1) Sample using Chebyshev / uniform grid;
      2) Identify grid indices that are local minima (f[i] <= f[i±1]);
      3) For each (x[i-1], x[i+1]) perform one 1D refinement (brent/golden section);
      4) Also refine near the two endpoints;
      5) Sort, deduplicate, keep the first top_k.
    """

    if hi <= lo: return []
    xs = cheb_nodes(lo, hi, max(5, n_grid), include_ends=True)
    fs = np.array([f(x) for x in xs], dtype=float)
    ok = np.isfinite(fs)
    xs, fs = xs[ok], fs[ok]
    if len(xs) == 0:
        return []
    cands = []
    # Endpoint local refinement (optional)
    if len(xs) >= 2:
        xm, fm = brent_min_1d(f, xs[0], xs[1], xatol);      cands.append((xm, fm))
        xm, fm = brent_min_1d(f, xs[-2], xs[-1], xatol);    cands.append((xm, fm))
    # Local minima triples
    for i in range(1, len(xs)-1):
        if fs[i] <= fs[i-1] and fs[i] <= fs[i+1]:
            a, b = xs[i-1], xs[i+1]
            xm, fm = brent_min_1d(f, a, b, xatol)
            if np.isfinite(fm):
                cands.append((xm, fm))
    # Fallback: the grid point with smallest f
    j = int(np.argmin(fs))
    cands.append((xs[j], fs[j]))
    # Sort and deduplicate (merge by x proximity)
    cands.sort(key=lambda t: t[1])
    uniq = []
    for x, fv in cands:
        if not uniq or abs(x - uniq[-1][0]) > 10*xatol:
            uniq.append((x, fv))
        if len(uniq) >= top_k:
            break
    return uniq

def pareto_filter_nd(F: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    # F: (N, k) objectives to be minimized -> returns non‑dominated mask
    N = F.shape[0]
    keep = np.ones(N, dtype=bool)
    for i in range(N):
        if not keep[i]: continue
        fi = F[i]
        dom = (F <= fi + eps).all(axis=1) & (F < fi - eps).any(axis=1)
        keep &= ~dom
        keep[i] = True
    return keep

def _as_union(U):
    """Normalize (a,b) or [(a,b),...] into a non‑empty list of union segments, sort by start and merge overlapping/close gaps."""
    if U is None:
        return []
    if isinstance(U, tuple) and len(U) == 2:
        a, b = float(U[0]), float(U[1])
        return [(a, b)] if b - a > EPS_SEG else []
    segs = []
    for s in U:
        if s is None: 
            continue
        a, b = map(float, s)
        if b - a > EPS_SEG:
            segs.append((a, b))
    if not segs:
        return []
    segs.sort()
    merged = []
    for a, b in segs:
        if not merged or a > merged[-1][1] + EPS_SEG:
            merged.append([a, b])
        else:
            merged[-1][1] = max(merged[-1][1], b)
    return [tuple(s) for s in merged]

def merge_union(segs):
    """Merge multiple union lists."""
    all_segs = []
    for U in segs:
        all_segs.extend(_as_union(U))
    return _as_union(all_segs)

# ==== Within‑axis geometry and objective/constraint cores (using your existing stable kernels) ====

# def _axis_pack(a: float, alpha0: float, alpha1: float, alpham: float, e: float):
#     p0 = pe_e(alpha0, a, e)
#     p1 = pe_e(alpha1, a, e)
#     q0 = q_from_pe(p0, a)
#     q1 = q_from_pe(p1, a)
#     Lc = chord_len(alpha0, alpha1, a, e)
#     arg = coslaw_arg(q0, q1, Lc)
#     m0 = slope_e(alpha0, e)
#     m1 = slope_e(alpha1, e)
#     mM = (e - np.cos(alpham)) / np.sin(alpham)
#     thetaE = -alpham + np.arctan2(mM, 1.0)   # stable
#     x0 = a*np.cos(alpha0) * (1.0 - e*e) / (1.0 - e*np.cos(alpha0))
#     x1 = a*np.cos(alpha1) * (1.0 - e*e) / (1.0 - e*np.cos(alpha1))
#     denom_min = min(1.0 - e*np.cos(alpha0),
#                     1.0 - e*np.cos(alpha1),
#                     1.0 - e*np.cos(alpham))
#     return dict(p0=p0,p1=p1,q0=q0,q1=q1,Lc=Lc,arg=arg,m0=m0,m1=m1,thetaE=thetaE,x0=x0,x1=x1,denom_min=denom_min)


def make_objs_for_VE(pVH, qVH, eVH, alpha0, alpha1):

    def f1_VE(e: float) -> float:
        
        M=(eVH**2-1)/(1-e**2)
        
        return M
        
    def f2_VE(e: float) -> float:

        gamma = 2*(e-1)*(1/alpha1-1/alpha0)
 
        return -gamma

    return f1_VE, f2_VE  

def make_objs_for_HE(pHH, qHH, eHH, alpha0, alpha1):

    def f1_HE(e: float) -> float:
        
        M=(eHH**2-1)/(1-e**2)
        
        return M
        
    def f2_HE(e: float) -> float:

        gamma = 2*(e-1)*(1/alpha1-1/alpha0)
 
        return -gamma

    return f1_HE, f2_HE  

# def make_objs_for_VE(pVH, qVH, cVE, alpha0, alpha1, alpham):
#     #                         m_tol, theta_max, cos_gmin,
#     #                         denom_tau, Q_MIN,
#     #                         ph0, ph1,
#     #                         VE arrangement (if already computed externally): A_ve = pHH + LHH/2 + d23
#     #                         A_ve: float | None = None,
#     #                         diag = None):
#     # def ok_VE(e: float) -> bool:
#     #     P = _axis_pack(aVE, alpha0, alpha1, alpham, e)
#     #     c_slope = abs(P["m1"] - P["m0"]) - m_tol
#     #     c_theta = P["thetaE"] - theta_max
#     #     c_denom = denom_tau - P["denom_min"]
#     #     c_qmin = Q_MIN - min(P["q0"], P["q1"])
#     #     c_clear0 = ph0 - P["p0"]
#     #     c_clear1 = ph1 - P["p1"]
#     #     c_arg = P["arg"] - cos_gmin
#     #     viols = [c_slope, c_theta, c_denom, c_qmin, c_clear0, c_clear1, c_arg]
#     #     if A_ve is not None:
#     #         c_arr = A_ve - P["x0"]      # need x_VE^0 ≥ A
#     #         viols.append(c_arr)
#     #     ok = max(viols) <= 0.0 and np.isfinite(sum(viols))
#     #     if diag:
#     #         diag.log("VE","ok_check", e=e, ok=ok, viols=viols, pack=P)
#     #     return ok

#     # Objectives (can be replaced as needed): arg the smaller the better; center angle the larger the better (take negative)

#     c=cVE
#     def f1_VE(e: float) -> float:
#         a = c/e
#         p0 = pe_e(alpha0, c, e)
#         p1 = pe_e(alpha1, c, e)
#         q0 = q_from_pe(p0, a)
#         q1 = q_from_pe(p1, a)
#         Lc = chord_len(alpha0, alpha1, c, e)
#         arg = coslaw_arg(q0, q1, Lc)
#         
#         return arg # _axis_pack(aVE, alpha0, alpha1, alpham, e)["arg"]
#     def f2_VE(e: float) -> float:
#         a = c/e
#         pm = pe_e(alpham, c, e)
#         qm = q_from_pe(pm, a)      
#         
#         return qm/pm*qVH/pVH#np.log(qm/pm)+np.log(qVH/pVH) #- _axis_pack(aVE, alpha0, alpha1, alpham, e)["thetaE"]

#     return f1_VE, f2_VE#ok_VE, f1_VE, f2_VE



# def make_objs_for_HE(pHH, qHH, cHE, alpha0, alpha1, alpham):
#     #                         m_tol, theta_max, cos_gmin,
#     #                         denom_tau, Q_MIN,
#     #                         ph0, ph1,
#     #                         # HE arrangement: x_HE^1 ≤ B1, B2
#     #                         B1: float | None = None,   # S - 0.1
#     #                         B2: float | None = None,   # pVH - LVH/2 + 0.6
#     #                         diag = None):
#     # # def ok_HE(e: float) -> bool:
#     # #     P = _axis_pack(aHE, alpha0, alpha1, alpham, e)
#     # #     c_slope = abs(P["m1"] - P["m0"]) - m_tol
#     # #     c_theta = P["thetaE"] - theta_max
#     # #     c_denom = denom_tau - P["denom_min"]
#     # #     c_qmin = Q_MIN - min(P["q0"], P["q1"])
#     # #     c_clear0 = ph0 - P["p0"]
#     # #     c_clear1 = ph1 - P["p1"]
#     # #     c_arg = P["arg"] - cos_gmin
#     # #     viols = [c_slope, c_theta, c_denom, c_qmin, c_clear0, c_clear1, c_arg]
#     # #     if B1 is not None:
#     # #         viols.append(P["x1"] - B1)  # need x_HE^1 ≤ B1
#     # #     if B2 is not None:
#     # #         viols.append(P["x1"] - B2)  # need x_HE^1 ≤ B2
#     # #     ok = max(viols) <= 0.0 and np.isfinite(sum(viols))
#     # #     if diag:
#     # #         diag.log("HE","ok_check", e=e, ok=ok, viols=viols, pack=P)
#     # #     return ok

#     c=cHE
    
#     def f3_HE(e: float) -> float:
#         a = c/e
#         p0 = pe_e(alpha0, c, e)
#         p1 = pe_e(alpha1, c, e)
#         q0 = q_from_pe(p0, a)
#         q1 = q_from_pe(p1, a)
#         Lc = chord_len(alpha0, alpha1, c, e)
#         arg = coslaw_arg(q0, q1, Lc)
#         return arg # _axis_pack(aHE, alpha0, alpha1, alpham, e)["arg"]
#     
#     def f4_HE(e: float) -> float:
#         a = c/e
#         pm = pe_e(alpham, c, e)
#         qm = q_from_pe(pm, a)      
#         
#         return qm/pm*qHH/pHH#np.log(qm/pm)+np.log(qHH/pHH) #- _axis_pack(aVE, alpha0, alpha1, alpham, e)["thetaE"]


#     return f3_HE, f4_HE#ok_HE, f3_HE, f4_HE

# ==== Analytical clipping for HE arrangement (at most two union segments) ====

def _cap_by_x_le_B_for_angle(a: float, cos_a: float, B: float,
                             base: Tuple[float,float],
                             diag, axis_tag: str):
    """
    K (1 - e^2)/(1 - e c) ≤ B  →  K e^2 - (B c) e + (B - K) ≥ 0
    Return intersection with base (at most two segments)
    """
    eL0, eU0 = base
    eL = max(0.0, eL0); eU = min(ONE_MINUS, eU0)
    if eL >= eU: return []
    K = a * cos_a
    a2 = K
    b2 = - (B * cos_a)
    c2 = (B - K)
    r1, r2 = stable_quadratic_roots(a2, b2, c2)  # may be NaN
    segs = []
    def cut(seg):
        lo, hi = seg
        lo = max(eL, lo); hi = min(eU, hi)
        if lo <= hi: segs.append((lo, hi))
    if np.isnan(r1) or np.isnan(r2):
        # discriminant < 0: check sign at e=0: c2 = B-K
        if c2 >= 0.0:
            cut((eL, eU))
        else:
            if diag: diag.log(axis_tag, "arrange_quad_no_real_root", B=B, base=base)
    else:
        lo, hi = r1, r2
        cut((eL, min(lo, eU)))
        cut((max(hi, eL), eU))
    if diag:
        diag.log(axis_tag, "arrange_caps", B=B, base=base, segs=segs)

    if not segs:
        diag.log(axis_tag, "arrange_caps", B=B, base=base, segs=segs)
    return segs

# -----------------------
# Feasible interval of e (coupling)
# -----------------------
def ev_intervals_given_eh(eh: float,
                          cVE: float, cos_a1_VE: float,
                          cHE: float, cos_a0_HE: float,
                          d34: float, cHH: float, cVH:float,
                          Ev_base: Tuple[float,float],
                          diag = None) -> List[Tuple[float,float]]:
    evL0, evU0 = Ev_base
    evL = max(0.0, evL0); evU = min(ONE_MINUS, evU0)
    if evL >= evU: 
        if diag: diag.log("VE","ev_from_eh_empty_base", eh=eh, base=Ev_base)
        return []
    Kv = cVE * cos_a1_VE
    Kh = cHE * cos_a0_HE
    denom_h = eh*(1.0 - eh * cos_a0_HE)
    if denom_h <= 0.0:
        if diag: diag.log("VE","ev_from_eh_bad_denom", eh=eh, denom=denom_h)
        return []
    R = Kh * (1.0 - eh*eh) / denom_h - d34 + 2*cHH - 2*cVH
    a2 = Kv - R * cos_a1_VE; a1 = R; a0 = - Kv

    if abs(a2)==0:
        if abs(a1) ==0:
            ok = (a0 >= 0.0) 
            return [(evL,evU)] if ok else []
        # linear a1 e + a0 (>=/<=) 0
        e0 = -a0 / a1
        # a1 > 0: [e0, +inf) ; a1 < 0: (-inf, e0]
        I = (max(evL, e0), evU) if a1 > 0 else (evL, min(evU, e0))
        return [I] if I[1] > I[0] else []

    
    r1, r2 = stable_quadratic_roots(a2, a1, a0)
    segs = []
    
    def cut(seg):
        lo, hi = seg
        lo = max(evL, lo); hi = min(evU, hi)
        if lo <= hi: segs.append((lo, hi))

    if a2>0:
        if np.isnan(r1) or np.isnan(r2):
            if c2 >= 0.0: cut((evL, evU))
            else:
                if diag: diag.log("VE","ev_from_eh_no_real_a2>0", eh=eh, R=R)
        else:
            lo, hi = r1, r2
            cut((evL, min(lo, evU)))
            cut((max(hi, evL), evU))
        if diag: diag.log("VE","ev_from_eh_a2>0", eh=eh, R=R, roots=(r1,r2), segs=segs)

    if a2<0:
        if np.isnan(r1) or np.isnan(r2):
            if c2 <= 0: 
                if diag: diag.log("VE","ev_from_eh_no_sol_with_a2<0", eh=eh, R=R)
                return segs
            else:
                if diag: diag.log("VE","ev_from_eh_no_real_a2>0", eh=eh, R=R)
        else:
            lo, hi = r1, r2
            cut((max(evL, lo), min(evU, hi)))     
        if diag: diag.log("VE","ev_from_eh_a2<0", eh=eh, R=R, roots=(r1,r2), segs=segs)

    return segs

def eh_intervals_given_ev(ev: float,
                          cVE: float, cos_a1_VE: float,
                          cHE: float, cos_a0_HE: float,
                          d34: float, cHH: float, cVH:float,
                          Eh_base: Tuple[float,float],
                          diag = None) -> List[Tuple[float,float]]:
    ehL0, ehU0 = Eh_base
    ehL = max(0.0, ehL0); ehU = min(ONE_MINUS, ehU0)
    if ehL >= ehU:
        if diag: diag.log("HE","eh_from_ev_empty_base", ev=ev, base=Eh_base)
        return []

    Kv = cVE * cos_a1_VE
    Kh = cHE * cos_a0_HE
    denom_v = ev*(1.0 - ev * cos_a1_VE)
    if denom_v <= 0.0:
        if diag: diag.log("HE","eh_from_ev_bad_denom", ev=ev, denom=denom_v)
        return []
    L = Kv * (1.0 - ev*ev) / denom_v + d34 + 2*cVH - 2*cHH
    a2 = Kh - L * cos_a0_HE; a1 = L ; a0 = - Kh

    if abs(a2)==0:
        if abs(a1) == 0:
            ok =  (a0 <= 0.0)
            return [(ehL,ehU)] if ok else []
        # linear a1 e + a0 (>=/<=) 0
        e0 = -a0 / a1
        # a1 > 0: (-inf, e0] ; a1 < 0: [e0, +inf)
        I = (ehL, min(ehU, e0)) if a1 > 0 else (max(ehL, e0), ehU)
        return [I] if I[1] > I[0] else []
    
    r1, r2 = stable_quadratic_roots(a2, a1, a0)
    segs = []
    
    def cut(seg):
        lo, hi = seg
        lo = max(ehL, lo); hi = min(ehU, hi)
        if lo <= hi: segs.append((lo, hi))

    if a2>0:
        if np.isnan(r1) or np.isnan(r2):
            if c2 >= 0.0: 
                if diag: diag.log("HE","eh_from_ev_no_sol_with_a2>0", ev=ev, L=L)
                return segs
            else:
                if diag: diag.log("HE","eh_from_ev_no_real_a2>0", ev=ev, L=L)

        else:
            lo, hi = r1, r2
            cut((max(ehL, lo), min(ehU, hi))) 
            if diag: diag.log("HE","eh_from_ev_a2>0", ev=ev, L=L, roots=(r1,r2), segs=segs)
    else:
        if np.isnan(r1) or np.isnan(r2):
            if c2 <= 0.0: 
                cut((ehL, ehU))
            else:
                if diag: diag.log("HE","eh_from_ev_no_real_a2<0", ev=ev, L=L)
        else:
            lo, hi = r1, r2
            cut((ehL, min(lo, ehU)))
            cut((max(hi, ehL), ehU))
        if diag: diag.log("HE","eh_from_ev_a2<0", ev=ev, L=L, roots=(r1,r2), segs=segs)
    return segs

# -----------------------
# Analytic feasible interval of e (initial screening)
# -----------------------
# ================== Diagnostic‑friendly analytic building blocks ==================

ONE_MINUS = np.nextafter(1.0, 0.0)

def quad_ineq_intervals(a2: float, a1: float, a0: float,
                        sense: Literal["ge", "le"],   # ge: >=0, le: <=0
                        dom: Tuple[float,float]) -> List[Tuple[float,float]]:
    """Solve a2 e^2 + a1 e + a0 (>= or <=) 0, intersect with dom, return union segments"""
    L, U = dom
    if not (L < U):
        return []

    # Degenerate to linear or constant
    if abs(a2) == 0 :
        if abs(a1) == 0:
            ok = (a0 >= 0.0) if sense == "ge" else (a0 <= 0.0)
            return [(L,U)] if ok else []
        # linear a1 e + a0 (>=/<=) 0
        e0 = -a0 / a1
        if sense == "ge":
            # a1 > 0: [e0, +inf) ; a1 < 0: (-inf, e0]
            I = (max(L, e0), U) if a1 > 0 else (L, min(U, e0))
            return [I] if I[1] > I[0] else []
        else:
            # a1 > 0: (-inf, e0] ; a1 < 0: [e0, +inf)
            I = (L, min(U, e0)) if a1 > 0 else (max(L, e0), U)
            return [I] if I[1] > I[0] else []

    # Quadratic: find roots and take interior/exterior based on opening direction and inequality
    D = a1*a1 - 4.0*a2*a0
    # Allow slight negative (numerical jitter) to be treated as 0
    th = 1e-16 * max(1.0, a1*a1, 4.0*abs(a2*a0))
    if D < 0.0 and D > -th:
        D = 0.0

    if D < 0.0:
        # No real roots: check the sign of the whole parabola at any point (e.g., midpoint)
        mid = 0.5*(L+U)
        val = a2*mid*mid + a1*mid + a0
        ok_all = (val >= 0.0) if sense == "ge" else (val <= 0.0)
        return [(L,U)] if ok_all else []

    sqrtD = math.sqrt(D)
    r1 = (-a1 - sqrtD) / (2.0*a2)
    r2 = (-a1 + sqrtD) / (2.0*a2)
    if r1 > r2:
        r1, r2 = r2, r1

    if sense == "ge":
        # >= 0 : if opening upward take outer (-inf,r1]∪[r2,+inf); if opening downward take inner
        if a2 > 0:
            segs = [(L, min(U, r1)), (max(L, r2), U)]
        else:
            segs = [(max(L, r1), min(U, r2))]
    else:
        # <= 0 : if opening upward take inner [r1,r2]; if opening downward take outer
        if a2 > 0:
            segs = [(max(L, r1), min(U, r2))]
        else:
            segs = [(L, min(U, r1)), (max(L, r2), U)]

    # Filter out zero‑length or invalid segments
    segs = [(a,b) for (a,b) in segs if b > a]
    return segs

def quad_outside_segments(aK: float, c: float, B: float,
                          base: Tuple[float,float],
                          diag = None,
                          axis: str = "VE", name: str = "quad_outside") -> List[Tuple[float,float]]:
    """
    Form: K*(1 - e^2)/(1 - e c) <= B
    Equivalent: K e^2 - (B c) e + (B - K) >= 0   (upward‐opening quadratic → “outer feasible”)
    Return intersection with base (at most two segments).
    """
    eL, eU = base
    eL = max(0.0, eL)
    eU = min(ONE_MINUS, eU)
    if eL >= eU:
        if diag: diag.log(axis, f"{name}_empty_base", base=base)
        return []

    A = aK
    b = -(B * c)
    cc = (B - aK)
    r1, r2 = stable_quadratic_roots(A, b, cc)

    if diag:
        disc = b*b - 4.0*A*cc
        scale = max(1.0, b*b, 4.0*abs(A)*abs(cc))
        diag.log(axis, f"{name}_roots",
                 A=A, b=b, c=cc, disc_raw=disc, scale=scale, roots=(r1, r2), base=(eL, eU))

    segs: List[Tuple[float,float]] = []

    def cut(lo, hi):
        lo2 = max(eL, lo)
        hi2 = min(eU, hi)
        if lo2 <= hi2:
            segs.append((lo2, hi2))
            if diag: diag.log(axis, f"{name}_seg_add", seg=(lo2, hi2))

    if np.isnan(r1) or np.isnan(r2):
        # discriminant < 0: check value at e=0: cc = B - K
        if cc >= 0.0:
            cut(eL, eU)   # always >=0 → fully feasible
        else:
            if diag: diag.log(axis, f"{name}_no_real_and_negative_at_0", cc=cc)
    else:
        lo, hi = (min(r1, r2), max(r1, r2))
        # outer: (-∞, lo] ∪ [hi, +∞)
        cut(eL, min(lo, eU))
        cut(max(hi, eL), eU)

    if diag: diag.log(axis, f"{name}_done", n=len(segs))
    return segs


def quad_inside_segment(aK: float, c: float, A_min: float,
                        base: Tuple[float,float],
                        diag = None,
                        axis: str = "VE", name: str = "quad_inside") -> List[Tuple[float,float]]:
    """
    Form: K*(1 - e^2)/(1 - e c) >= A_min
    Equivalent: K e^2 - (A_min c) e + (A_min - K) <= 0   (upward‐opening quadratic → “inner feasible”)
    Return intersection with base (at most one segment).
    """
    eL, eU = base
    eL = max(0.0, eL)
    eU = min(ONE_MINUS, eU)
    if eL >= eU:
        if diag: diag.log(axis, f"{name}_empty_base", base=base)
        return []

    A = aK
    b = -(A_min * c)
    cc = (A_min - aK)
    r1, r2 = stable_quadratic_roots(A, b, cc)

    if diag:
        disc = b*b - 4.0*A*cc
        scale = max(1.0, b*b, 4.0*abs(A)*abs(cc))
        diag.log(axis, f"{name}_roots",
                 A=A, b=b, c=cc, disc_raw=disc, scale=scale, roots=(r1, r2), base=(eL, eU))

    if np.isnan(r1) or np.isnan(r2):
        # discriminant < 0: check value at e=0: cc = A_min - K
        if cc <= 0.0:
            seg = (eL, eU)   # always ≤0 → fully feasible
            if diag: diag.log(axis, f"{name}_all_ok_no_real", seg=seg)
            return [seg]
        else:
            if diag: diag.log(axis, f"{name}_all_bad_no_real", cc=cc)
            return []
    else:
        lo, hi = (min(r1, r2), max(r1, r2))
        lo2 = max(eL, lo)
        hi2 = min(eU, hi)
        if lo2 <= hi2:
            seg = (lo2, hi2)
            if diag: diag.log(axis, f"{name}_seg", seg=seg)
            return [seg]
        else:
            if diag: diag.log(axis, f"{name}_no_overlap", roots=(lo,hi), base=(eL,eU))
            return []


def intersect_union(unionA: List[Tuple[float,float]],
                    unionB: List[Tuple[float,float]],
                    diag = None,
                    axis: str = "VE",
                    name: str = "intersect") -> List[Tuple[float,float]]:
    """
    Intersect two unions (several segments each), merge adjacent small segments.
    """
    # if diag:
        # diag.log(axis, f"{name}_input", A=unionA, B=unionB)
    out: List[Tuple[float,float]] = []
    for a0, a1 in unionA:
        for b0, b1 in unionB:
            lo = max(a0, b0)
            hi = min(a1, b1)
            if lo <= hi:
                out.append((lo, hi))
                # if diag: diag.log(axis, f"{name}_hit", seg=(lo, hi))
    if not out:
        if diag: diag.log(axis, f"{name}_empty_after")
        return []
    # Merge adjacent
    out.sort()
    merged: List[List[float]] = []
    for s0, s1 in out:
        if not merged or s0 > merged[-1][1] + 1e-12:
            merged.append([s0, s1])
        else:
            merged[-1][1] = max(merged[-1][1], s1)
    res = [ (s[0], s[1]) for s in merged ]
    # if diag:
        # diag.log(axis, f"{name}_merged", before=len(out), after=len(res), segs=res)
    return res

# ================== VE HE analytical assembly (with diagnostics) ==================

def build_VE_analytic_union(cVE: float,
                            alpha0_VE: float, alpha1_VE: float, alpham_VE: float,
                            tau: float,                # denominator threshold
                            m_tol: float,              # slope difference tolerance
                            theta_max: float,          # upper bound of center angle
                            Q_MIN: float,              # lower bound of q
                            ph0: float, ph1: float,    # clearance
                            A_VE: float,               # VE arrangement constant = pHH + LHH/2 + d23
                            e_VH: float,               # Magnification restriction
                            base: Tuple[float,float] = (0.0, ONE_MINUS),
                            mag = 100,
                            rate = 10,
                            diag = None,
                            verbose = False,
                            ) -> List[Tuple[float,float]]:
    """
    Sequentially clip:
    1) denominator threshold (multiple angles) & center angle upper bound (single value); → single segment
    2) slope difference |m1 - m0| <= m_tol (linear band); → single segment or empty
    3) clearance (both endpoints "inner feasible"); → intersect
    4) VE arrangement (inner feasible): x_VE^0 >= A_VE; → intersect
    5) q_min (both endpoints "outer feasible"); → intersect (may split a single segment into two)
    Return union segment list (possibly 1–2 segments).
    """
    # Start
    # if diag: diag.log("VE", "start", base=base)

    gs=[]

    eL0, eU0 = base
    eL = max(0.0, eL0)
    eU = min(ONE_MINUS, eU0)
    if eL >= eU:
        if diag: diag.log("VE","base_empty_after_clip", base=base, eL=eL, eU=eU)
        return [], gs
    if verbose:
        print(f'VE start')

    # 1) denominator threshold + center angle upper bound
    caps = []
    for tag, ca in (("a0", np.cos(alpha0_VE)),
                    ("a1", np.cos(alpha1_VE)),
                    ("am", np.cos(alpham_VE))):
        if ca > 0.0:
            cap = (1.0 - tau)/ca
            caps.append(cap)
            # if diag: diag.log("VE","cap_denom", which=tag, cos=ca, cap=cap)
        else:
            if diag: diag.log("VE","cap_denom_skip", which=tag, cos=ca)
    e_cap = min(caps) if caps else eU

    e_cent = np.cos(alpham_VE) + np.sin(alpham_VE) * np.tan(theta_max + alpham_VE)

    theta_min=1e-3
    e_cent_low = np.cos(alpham_VE) + np.sin(alpham_VE) * np.tan(theta_min + alpham_VE)
    # if diag: diag.log("VE","cap_theta", e_cent=e_cent, theta_max=theta_max, alpham=alpham_VE)
    
    eL1 = max(eL, e_cent)
    eU1 = min(eU, e_cap, e_cent_low)
    if eL1>eU1:
        if diag: diag.log("VE","empty_after_caps_and_cent")
        return [],gs
    U: List[Tuple[float,float]] = [(eL1, eU1)]
    # if diag: diag.log("VE","after_caps", segs=U)
    if verbose:
        print(f'VE:after_caps_and_cent,U={U}')

    gs.append(eL1-eU1)

    # 2) slope difference band
    s0, s1 = np.sin(alpha0_VE), np.sin(alpha1_VE)
    A = 1.0/s1 - 1.0/s0
    B = -np.cos(alpha1_VE)/s1 + np.cos(alpha0_VE)/s0
    # if abs(A) < 1e-14:
    #     if abs(B) > m_tol:
    #         if diag: diag.log("VE","slope_band_impossible", A=A, B=B, m_tol=m_tol)
    #         return []
    #     else:
    #         if diag: diag.log("VE","slope_band_trivial", A=A, B=B, m_tol=m_tol)
    # else:
    lo = (m_tol - B)/A
    hi = (-m_tol - B)/A
    if lo > hi: lo, hi = hi, lo
    band = [(lo, hi)]
    # if diag: diag.log("VE","slope_band", A=A, B=B, m_tol=m_tol, band=band)
    U = intersect_union(U, band, diag=diag, axis="VE", name="slope_intersect")
    gs.append(max(lo,eL1)-min(hi,eU1))
    if not U:
        if diag: diag.log("VE","empty_after_slope")
        return [],gs

    if verbose:
        print(f'VE:after_slope,U={U}')

    # 2.5) Magnification threshold and stationary
    lo_M = 1 - np.sqrt( 1/rate/(1/alpha1_VE**2-1/alpha0_VE**2))
    hi_M = mag*(1+1/rate-e_VH)
    if lo_M>hi_M:
        if diag:diag.log("VE","VE empty interval for M")
        return [],gs
    seg_M = [(lo_M, hi_M)]

    if verbose:
        print(f'VE:after_M,seg_M={seg_M}')
    gs.append(max(lo_M,U[0][0])-min(hi_M,U[0][1]))
    U = intersect_union(U, seg_M, diag=diag, axis="VE", name="M_intersect")
    if not U:
        if diag:diag.log("VE","VE empty interval for M")
        return [],gs
    if verbose:
        print(f'VE:after_M,U={U}')

    # 3) clearance (two "inner feasible" constraints)
    c0, c1 = np.cos(alpha0_VE), np.cos(alpha1_VE)
    K0 = cVE- ph0 * c0#aVE       # note: K for p = a
    K1 = cVE- ph1 * c1#aVE
    
    seg_clear0 = quad_ineq_intervals(K0, ph0, -cVE, sense = "le", dom = (eL1, eU1))
    seg_clear1 = quad_ineq_intervals(K1, ph1, -cVE, sense = "le", dom = (eL1, eU1))
    # seg_clear0 = quad_inside_segment(K0, c0, ph0, (eL1, eU1), diag=diag, axis="VE", name="clear0")
    # seg_clear1 = quad_inside_segment(K1, c1, ph1, (eL1, eU1), diag=diag, axis="VE", name="clear1")
    if verbose:
        print(f'VE:after_seg,seg_clear0={seg_clear0}')
        print(f'VE:after_seg,seg_clear1={seg_clear1}')
        
    if not seg_clear0 or not seg_clear1:
        if diag: diag.log("VE","empty_clear_stage", seg0=seg_clear0, seg1=seg_clear1)
        return [], gs
    U = intersect_union(U, seg_clear0, diag=diag, axis="VE", name="inter_clear0")
    if len(U)>=1:
        gs.append(U[0][0]-U[0][1])
    if not U:
        if diag: diag.log("VE","empty_after_clear0")
        return [], gs
    U = intersect_union(U, seg_clear1, diag=diag, axis="VE", name="inter_clear1")
    if len(U)>=1:
        gs.append(U[0][0]-U[0][1])
    if not U:
        if diag: diag.log("VE","empty_after_clear1")
        return [], gs
        
    if verbose:
        print(f'VE:after_seg,U={U}')

    # 4) VE arrangement (inner: x_VE^0 >= A_VE)
    cx = np.cos(alpha0_VE)
    Kx = (cVE - A_VE)* cx#aVE * np.cos(alpha0_VE)   # K for x^0 = a*cos(alpha0)
    seg_arr = quad_ineq_intervals(Kx, A_VE, -cVE*cx, sense = "le", dom = (eL1, eU1))
    # seg_arr = quad_inside_segment(Kx, cx, A_VE, (eL1, eU1), diag=diag, axis="VE", name="arrange_ve")
    if not seg_arr:
        if diag: diag.log("VE","empty_arrange_stage")
        return [], gs
    U = intersect_union(U, seg_arr, diag=diag, axis="VE", name="inter_arrange_ve")
    if len(U)>=1:
        gs.append(U[0][0]-U[0][1])    
    if not U:
        if diag: diag.log("VE","empty_after_arrange")
        return [], gs
        
    if verbose:        
        print(f'VE:after_arrange,U={U}')
    # 5) q_min (right endpoint "outer feasible")
    a2 = Q_MIN * np.cos(alpha1_VE) + cVE
    a1 = -Q_MIN -2 * cVE * np.cos(alpha1_VE)
    a0 = cVE
    Uq = quad_ineq_intervals(a2, a1, a0, sense = "ge", dom = (eL1, eU1))
    # pbar = 2.0*aVE - Q_MIN
    # Uq0 = quad_outside_segments(K0, c0, pbar, (eL1, eU1), diag=diag, axis="VE", name="qmin_a0")
    if not Uq:
        if diag: diag.log("VE","qmin_all_bad")
        return [], gs
    U = intersect_union(U, Uq, diag=diag, axis="VE", name="inter_qmin_a0")
    if len(U)>=2:
        gs.append(min(U[0][0]-U[0][1],U[1][0]-U[1][1]))
    elif len(U)>=1:
        gs.append(U[0][0]-U[0][1])
    if not U:
        if diag: diag.log("VE","empty_after_qmin")
        return [], gs
    if verbose:
        print(f'VE:after_qmin,U={U}')
    
    # gamma/(1/alpha1-1/alpha0)/ 2+1>=e
    
    if diag: diag.log("VE","VE_final_union", segs=U, n=len(U))
    return U, gs

def build_HE_analytic_union(cHE: float,
                            alpha0_HE: float, alpha1_HE: float, alpham_HE: float,
                            tau: float,                # denominator threshold
                            m_tol: float,              # slope difference tolerance
                            theta_max: float,          # upper bound of center angle
                            Q_MIN: float,              # lower bound of q
                            ph0: float, ph1: float,    # clearance (both endpoints)
                            B_list: List[float],       # list of HE arrangement upper bound constants: e.g. [S-0.1, pVH-LVH/2+0.6]
                            e_HH: float,               # Magnification restriction
                            base: Tuple[float,float] = (0.0, ONE_MINUS),
                            mag = 200,
                            rate = 10,
                            diag = None,
                            verbose=False,
                            ) -> List[Tuple[float,float]]:
    """
    HE axis analytical clipping assembly (returns union segments of e):
      1) denominator threshold (multiple angles) & center angle upper bound → single segment
      2) endpoint slope difference |m1-m0| ≤ m_tol      → single segment or empty
      3) clearance (both endpoints inner feasible)          → intersect
      4) HE arrangement two constraints x_HE^1 ≤ B          → outer union, intersect one by one
      5) q_min (both endpoints outer feasible)          → intersect (may split into two segments)
    """
    axis = "HE"
    # if diag: diag.log(axis, "start", base=base)
    gs=[]

    eL0, eU0 = base
    eL = max(0.0, eL0)
    eU = min(ONE_MINUS, eU0)
    if eL >= eU:
        if diag: diag.log(axis, "base_empty_after_clip", base=base, eL=eL, eU=eU)
        return [], gs
    if verbose:
        print(f'HE start')
    # 1) denominator thresholds + center angle cap
    caps = []
    for tag, ca in (("a0", np.cos(alpha0_HE)),
                    ("a1", np.cos(alpha1_HE)),
                    ("am", np.cos(alpham_HE))):
        if ca > 0.0:
            cap = (1.0 - tau)/ca
            caps.append(cap)
            # if diag: diag.log(axis, "cap_denom", which=tag, cos=ca, cap=cap)
        else:
            if diag: diag.log(axis, "cap_denom_skip", which=tag, cos=ca)
    e_cap = min(caps) if caps else eU

    e_cent = np.cos(alpham_HE) + np.sin(alpham_HE) * np.tan(theta_max + alpham_HE)
    
    theta_min=1e-3
    e_cent_low = np.cos(alpham_HE) + np.sin(alpham_HE) * np.tan(theta_min + alpham_HE)
    # if diag: diag.log(axis, "cap_theta", e_cent=e_cent, theta_max=theta_max, alpham=alpham_HE)

    eL1 = max(eL, e_cent)
    eU1 = min(eU, e_cap,e_cent_low)
    if eL1>eU1:
        if diag: diag.log("HE","empty_after_caps_and_cent")
        return [],gs
    U: List[Tuple[float,float]] = [(eL1, eU1)]
    # if diag: diag.log(axis, "after_caps", segs=U)    
    if verbose:
        print(f'HE:after_caps_and_cent,U={U}')
    
    gs.append(eL1-eU1)
    
    # 2) slope difference band |m1 - m0| <= m_tol
    s0, s1 = np.sin(alpha0_HE), np.sin(alpha1_HE)
    A = 1.0/s1 - 1.0/s0
    B = -np.cos(alpha1_HE)/s1 + np.cos(alpha0_HE)/s0
    # if abs(A) < 1e-14:
    #     if abs(B) > m_tol:
    #         if diag: diag.log(axis, "slope_band_impossible", A=A, B=B, m_tol=m_tol)
    #         return []
    #     else:
    #         if diag: diag.log(axis, "slope_band_trivial", A=A, B=B, m_tol=m_tol)
    # else:
    lo = (m_tol - B)/A
    hi = (-m_tol - B)/A
    if lo > hi: lo, hi = hi, lo
    band = [(lo, hi)]
    # if diag: diag.log(axis, "slope_band", A=A, B=B, m_tol=m_tol, band=band)
    U = intersect_union(U, band, diag=diag, axis=axis, name="slope_intersect")
    gs.append(max(lo,eL1)-min(hi,eU1))
    if not U:
        if diag: diag.log(axis, "empty_after_slope")
        return [], gs
    if verbose:
        print(f'HE:after_slope,U={U}')

    
    # 2.5) Magnification threshold and stationary
    lo_M = 1 - np.sqrt( 1/rate/(1/alpha1_HE**2-1/alpha0_HE**2))
    hi_M = mag*(1+1/rate-e_HH)
    if lo_M>hi_M:
        if diag:diag.log("HE","HE empty interval for M")
        return [], gs
    seg_M = [(lo_M, hi_M)]
    if verbose:
        print(f'HE:after_M,seg_M={seg_M}')
    gs.append(max(lo_M,U[0][0])-min(hi_M,U[0][1]))
    U = intersect_union(U, seg_M, diag=diag, axis="HE", name="M_intersect")
    if not U:
        return [], gs
    if verbose:
        print(f'HE:after_M,U={U}')
    
    
    # 3) clearance: p(αi,e) >= ph_i  →  K e^2 - (ph_i c_i)e + (ph_i - K) <= 0  (inner)
    c0, c1 = np.cos(alpha0_HE), np.cos(alpha1_HE)
    K0 = cHE- ph0 * c0#aVE       # note: K for p = a
    K1 = cHE- ph1 * c1#aVE
    
    seg_clear0 = quad_ineq_intervals(K0, ph0, -cHE, sense = "le", dom = (eL1, eU1))
    seg_clear1 = quad_ineq_intervals(K1, ph1, -cHE, sense = "le", dom = (eL1, eU1))
  
    # c0, c1 = np.cos(alpha0_HE), np.cos(alpha1_HE)
    
    # Kp = aHE  # K for p = a
    # seg_clear0 = quad_inside_segment(Kp, c0, ph0, (eL1, eU1), diag=diag, axis=axis, name="clear0")
    # seg_clear1 = quad_inside_segment(Kp, c1, ph1, (eL1, eU1), diag=diag, axis=axis, name="clear1")

    if verbose:
        print(f'HE:after_seg,seg_clear0={seg_clear0}')
        print(f'HE:after_seg,seg_clear1={seg_clear1}')    
    if not seg_clear0 or not seg_clear1:
        if diag: diag.log(axis, "empty_clear_stage", seg0=seg_clear0, seg1=seg_clear1)
        return [], gs

    # for i in range(len(seg_clear0)):
    #     seg = seg_clear0[i]
    #     seg_clear0[i] = (seg[0]+INTERV_SPACE, seg[1]-INTERV_SPACE)

    # for i in range(len(seg_clear1)):
    #     seg = seg_clear1[i]
    #     seg_clear1[i] = (seg[0]+INTERV_SPACE, seg[1]-INTERV_SPACE)
    
    U = intersect_union(U, seg_clear0, diag=diag, axis=axis, name="inter_clear0")
    if len(U)>=1:
        gs.append(U[0][0]-U[0][1])
    if not U:
        if diag: diag.log(axis, "empty_after_clear0")
        return [], gs
    U = intersect_union(U, seg_clear1, diag=diag, axis=axis, name="inter_clear1")
    if len(U)>=1:
        gs.append(U[0][0]-U[0][1])
    if not U:
        if diag: diag.log(axis, "empty_after_clear1")
        return [], gs
        
    if verbose:
        print(f'HE:after_seg,U={U}')

    # 4) HE arrangement: x_HE^1(e) <= B_k  →  Kx e^2 - (B_k c1)e + (B_k - Kx) >= 0 (outer)
    #    Kx = aHE * cos(alpha1_HE), c1 = cos(alpha1_HE)
    # Kx = aHE * c1
    if B_list:
        for i, Bcap in enumerate(B_list):
            Kx = (cHE - Bcap)* c1
            if i<2:
                parts = quad_ineq_intervals(Kx, Bcap, -cHE*c1, sense = "ge", dom = (eL1, eU1))
                
            if i==2:
                parts = quad_ineq_intervals(Kx, Bcap, -cHE*c1, sense = "le", dom = (eL1, eU1))

            # parts = quad_outside_segments(Kx, c1, Bcap, (eL, eU1),
            #                               diag=diag, axis=axis, name=f"arrange_he_B{i}")
            if not parts:
                if diag: diag.log(axis, "arrange_he_B_empty_after_%d"%i, B=Bcap)
                return [], gs
            # if diag and diag.gen_index>20 and diag.gen_index<22:
            #     if i==2:
            #         print(f"Kx={Kx}, parts={parts}, U={U}")#dom={(eL1, eU1)},
            U = intersect_union(U, parts, diag=diag, axis=axis, name=f"inter_arrange_he_B{i}")
            if len(U)>=2:
                gs.append(min(U[0][0]-U[0][1],U[1][0]-U[1][1]))
            elif len(U)>=1:
                gs.append(U[0][0]-U[0][1])
            # print("952 U:", U)
            if not U:
                if diag: diag.log(axis, "empty_after_arrange_he", B=Bcap)
                return [], gs
    else:
        if diag: diag.log(axis, "arrange_he_skip", reason="empty_B_list")
    if verbose:
        print(f'HE:after_arrange,U={U}')
    # print("------------------------")
    
    # 5) q_min: p(αi,e) <= pbar (=2a-Qmin) →  a e^2 - (pbar c_i)e + (pbar - a) >= 0  (outer)
    a2 = Q_MIN * np.cos(alpha1_HE) + cHE
    a1 = -Q_MIN - 2 * cHE * np.cos(alpha1_HE)
    a0 = cHE
    Uq = quad_ineq_intervals(a2, a1, a0, sense = "ge", dom = (eL1, eU1))
    # pbar = 2.0*aHE - Q_MIN
    # Uq0 = quad_outside_segments(aHE, c0, pbar, (eL, eU1), diag=diag, axis=axis, name="qmin_a0")
    if not Uq:
        if diag: diag.log(axis, "qmin_all_bad")
        return [], gs
    U = intersect_union(U, Uq, diag=diag, axis=axis, name="inter_qmin")
    # print("966 U:", U)
    if len(U)>=2:
        gs.append(min(U[0][0]-U[0][1],U[1][0]-U[1][1]))
    elif len(U)>=1:
        gs.append(U[0][0]-U[0][1])
    if not U:
        if diag: diag.log(axis, "empty_after_qmin")
        return [], gs
    if verbose:
        print(f'HE:after_qmin,U={U}')
    
    if diag: diag.log(axis, "HE_final_union", segs=U, n=len(U))
    return U, gs


# -----------------------
# Inner coupling search for e
# -----------------------
# ==== Two‑objective Tchebycheff within a segment (with diagnostics) ====

# def two_obj_tcheby_on_segment(
#     seg: Tuple[float,float],
#     g1: Callable[[float], float], g2: Callable[[float], float],
#     # ok: Callable[[float], bool],
#     weights: List[Tuple[float,float]] = [(1,0),(0,1),(1,1),(2,1),(1,2),(3,2),(2,3)],
#     xatol: float = 1e-6,
#     diag = None,
#     axis_tag: str = "SEG"
# ) -> List[Tuple[float,float,float]]:
#     lo, hi = seg
#     if hi <= lo: return []
#     # Ideal point (single objective minima each)
#     e1, f1 = brent_min_1d(lambda x: g1(x), lo, hi, xatol )#if ok(x) else np.inf, lo, hi, xatol)
#     e2, f2 = brent_min_1d(lambda x: g2(x), lo, hi, xatol )#if ok(x) else np.inf, lo, hi, xatol)
#     z1, z2 = f1, f2
#     pts = []
#     for x in [lo, hi, e1, e2]:
#         # if ok(x):
#         pts.append((x, g1(x), g2(x)))
#     hits = 0
#     for w1, w2 in weights:
#         def T(x):
#             # if not ok(x): return np.inf
#             return max(w1*(g1(x)-z1), w2*(g2(x)-z2))
#         xm, val = brent_min_1d(T, lo, hi, xatol)
#         if np.isfinite(val):# and ok(xm):
#             pts.append((xm, g1(xm), g2(xm)))
#             hits += 1
#     if diag:
#         diag.log(axis_tag, "tcheby_scan", seg=seg, z=(z1,z2), n_pts=len(pts), hits=hits)
#     if not pts: return []
#     A = np.array([[p[1], p[2]] for p in pts])
#     keep = pareto_filter_nd(A)
#     kept = [pts[i] for i in range(len(pts)) if keep[i]]
#     if diag:
#         diag.log(axis_tag, "tcheby_pareto", seg=seg, kept=len(kept), removed=len(pts)-len(kept))
#     return kept


# def two_obj_tcheby_on_union(
#     U,                         # single segment (lo,hi) or union [(a,b),...]
#     g1: callable, g2: callable,
#     weights = ((1,0),(0,1),(1,1),(2,1),(1,2),(3,2),(2,3)),
#     xatol: float = 1e-6,
#     diag = None,
#     axis_tag: str = "SEG",
#     grid_n: int = 33,
#     top_k_per_weight: int = 2
# ):

#     # U = _as_union(U)
#     if not U: 
#         if diag: diag.log(axis_tag, "tcheby_empty_union")
#         return []
#     pts = []

#     # 1) endpoints are mandatory
#     for (a,b) in U:
#         pts.append((a, g1(a), g2(a)))
#         pts.append((b, g1(b), g2(b)))

#     # 2) ideal point (minima over the whole union)
#     z1 = np.inf; z2 = np.inf
#     for (a,b) in U:
#         m1 = brent_min_1d_multi(lambda x: g1(x), a, b, xatol, n_grid=grid_n, top_k=1)
#         m2 = brent_min_1d_multi(lambda x: g2(x), a, b, xatol, n_grid=grid_n, top_k=1)
#         if m1: z1 = min(z1, m1[0][1]); pts.append((m1[0][0], g1(m1[0][0]), g2(m1[0][0])))
#         if m2: z2 = min(z2, m2[0][1]); pts.append((m2[0][0], g1(m2[0][0]), g2(m2[0][0])))
#     if not np.isfinite(z1) or not np.isfinite(z2):
#         # extreme case: functions are NaN/inf everywhere
#         if diag: diag.log(axis_tag, "tcheby_no_ideal")
#         return []

#     # 3) weighted Tchebycheff scan (do multi‑bracket refinement on each sub‑segment, keep top‑k)
#     hits = 0
#     for w1, w2 in weights:
#         def T(x): return max(w1*(g1(x)-z1), w2*(g2(x)-z2))
#         for (a,b) in U:
#             mins = brent_min_1d_multi(T, a, b, xatol, n_grid=grid_n, top_k=top_k_per_weight)
#             for (xm, val) in mins:
#                 if np.isfinite(val):
#                     pts.append((xm, g1(xm), g2(xm)))
#                     hits += 1

#     # 4) deduplicate + Pareto filter
#     if diag: diag.log(axis_tag, "tcheby_scan", segs=U, z=(float(z1), float(z2)), n_pts=len(pts), hits=hits)

#     # deduplicate (merge by x proximity)
#     pts.sort(key=lambda t: t[0])
#     uniq = []
#     for p in pts:
#         if not uniq or abs(p[0]-uniq[-1][0]) > 10*xatol:
#             uniq.append(p)
#     A = np.array([[p[1], p[2]] for p in uniq], float)
#     keep = pareto_filter_nd(A)
#     kept = [uniq[i] for i in range(len(uniq)) if keep[i]]
#     if diag: diag.log(axis_tag, "tcheby_pareto", kept=len(kept), removed=len(uniq)-len(kept))
#     return kept

def two_obj_tcheby_on_union(
    U, g1, g2,
    weights=((1,0),(0,1),(1,1),(2,1),(1,2)),
    xatol=1e-6, 
    diag=None, 
    axis_tag="SEG",
    grid_n=17,     # ↓ smaller coarse grid
    refine_k=2     # only select top-k candidates per segment for refinement
):

    # U = _as_union(U)
    if not U:
        if diag: diag.log(axis_tag, "tcheby_empty_union")
        return []

    # endpoints and single‑objective ideal points (one inexpensive brent per segment)
    pts = []
    z1 = np.inf; z2 = np.inf
    for (a,b) in U:
        # endpoints
        g1a, g2a = g1(a), g2(a)
        g1b, g2b = g1(b), g2(b)
        pts.extend([(a,g1a,g2a), (b,g1b,g2b)])
        # segment minima (fast multi‑start brent -> take only 1)
        m1 = brent_min_1d_multi(lambda x: g1(x), a, b, xatol, n_grid=grid_n, top_k=1)
        m2 = brent_min_1d_multi(lambda x: g2(x), a, b, xatol, n_grid=grid_n, top_k=1)
        if m1:
            z1 = min(z1, m1[0][1]); x = m1[0][0]; pts.append((x, g1(x), g2(x)))
        if m2:
            z2 = min(z2, m2[0][1]); x = m2[0][0]; pts.append((x, g1(x), g2(x)))

    if not np.isfinite(z1) or not np.isfinite(z2):
        if diag: diag.log(axis_tag, "tcheby_no_ideal")
        return []

    # —— coarse grid + Tcheby value, pick top‑k then refine —— 
    hits = 0
    for (a,b) in U:
        xs = cheb_nodes(a, b, grid_n, include_ends=True)
        # pre‑compute g1,g2 in vectorized way (high cache hit rate)
        G1 = np.array([g1(x) for x in xs]); G2 = np.array([g2(x) for x in xs])
        for (w1,w2) in weights:
            T = np.maximum(w1*(G1 - z1), w2*(G2 - z2))
            # take the top‑k smallest grid points and refine each in its neighborhood
            idxs = np.argsort(T)[:refine_k]
            for i in idxs:
                lo = xs[max(0, i-1)]; hi = xs[min(len(xs)-1, i+1)]
                if hi <= lo: 
                    xm = xs[i]
                else:
                    xm, _ = brent_min_1d(lambda x: max(w1*(g1(x)-z1), w2*(g2(x)-z2)), lo, hi, xatol)
                pts.append((xm, g1(xm), g2(xm))); hits += 1

    # deduplicate + Pareto
    pts.sort(key=lambda t: t[0])
    uniq=[]
    for p in pts:
        if not uniq or abs(p[0]-uniq[-1][0]) > 10*xatol:
            uniq.append(p)
    A = np.array([[p[1],p[2]] for p in uniq], float)
    keep = pareto_filter_nd(A)
    kept = [uniq[i] for i in range(len(uniq)) if keep[i]]
    if diag: diag.log(axis_tag, "tcheby_pareto_fast",
                      segs=U, kept=len(kept), removed=len(uniq)-len(kept), hits=hits)
    return kept


# ==== Small front: 4‑objective Pareto + representative point (with diagnostics) ====

# def inner_star_front(
#     # geometric constants
#     aVE: float, aHE: float,
#     alpha1_VE: float, alpha0_HE: float,
#     d34: float, cHH: float, cVH: float,
#     # within‑axis base feasible segments (VE single segment; HE can be multiple to accommodate “arrangement” analytical clipping)
#     Ev_base: Tuple[float,float] | List[Tuple[float,float]],
#     Eh_base: Tuple[float,float] | List[Tuple[float,float]],
#     # within‑axis feasibility and objectives
#     # ok_VE: Callable[[float], bool],
#     # ok_HE: Callable[[float], bool],
#     f1_VE: Callable[[float], float],
#     f2_VE: Callable[[float], float],
#     f3_HE: Callable[[float], float],
#     f4_HE: Callable[[float], float],
#     # parameters
#     Nv: int = 25, Nh: int = 25, xatol: float = 1e-6,
#     return_all: bool = False,
#     diag = None
# ):
#     cv = np.cos(alpha1_VE)
#     ch = np.cos(alpha0_HE)

#     cand = []
#     print(Ev_base)
#     print(len(Ev_base))
#     # —— Direction 1: fix e_v, scan HE union and do 2‑objective —— 
#     ev_nodes = cheb_nodes(Ev_base[0], Ev_base[1], Nv, include_ends=True) if Ev_base[1] > Ev_base[0] else []
#     he_segments = Eh_base if isinstance(Eh_base, list) else [Eh_base]
#     print("22222")
#     for ev in ev_nodes:
#         # if not ok_VE(ev):
#         #     if diag: diag.log("VE","skip_ev_axis_not_ok", ev=ev)
#         #     continue
#         # further clip HE using coupling (note: HE “arrangement” is already represented in he_segments)
#         segs_total = []
#         for seg in he_segments:
#             sub = eh_intervals_given_ev(ev, aVE, cv, aHE, ch, d34, cHH, cVH, seg, diag=diag)
#             segs_total.extend(sub)
#         if not segs_total:
#             if diag: diag.log("HE","no_eh_after_coupling", ev=ev)
#             continue
#         # within each segment, do HE 2‑objective Tchebycheff
#         for seg in segs_total:
#             pts = two_obj_tcheby_on_segment(seg, f3_HE, f4_HE, #ok_HE,
#                                             xatol=xatol, diag=diag, axis_tag="HE")
#             for (eh, f3, f4) in pts:
#                 cand.append((ev, eh, f1_VE(ev), f2_VE(ev), f3, f4))
#                 print("cand add:",[ev, eh, f1_VE(ev), f2_VE(ev), f3, f4])

#     print("V switch to H")

#     # —— Direction 2: fix e_h, scan VE union and do 2‑objective —— 
#     eh_nodes = []
#     for seg in he_segments:
#         eh_nodes.extend(list(cheb_nodes(seg[0], seg[1], Nh, include_ends=True)))
#     for eh in eh_nodes:
#         # if not ok_HE(eh):
#         #     if diag: diag.log("HE","skip_eh_axis_not_ok", eh=eh)
#         #     continue
#         segs = ev_intervals_given_eh(eh, aVE, cv, aHE, ch, d34, cHH, cVH, Ev_base, diag=diag)
#         if not segs:
#             if diag: diag.log("VE","no_ev_after_coupling", eh=eh)
#             continue
#         for seg in segs:
#             pts = two_obj_tcheby_on_segment(seg, f1_VE, f2_VE, #ok_VE,
#                                             xatol=xatol, diag=diag, axis_tag="VE")
#             for (ev, f1, f2) in pts:
#                 cand.append((ev, eh, f1, f2, f3_HE(eh), f4_HE(eh)))
#                 print("cand add:",(ev, eh, f1, f2, f3_HE(eh), f4_HE(eh)))

#     if diag: diag.log("STAR","cand_count", n=len(cand))
#     if not cand:
#         if diag: diag.log("STAR","empty_front")
#         return (np.nan, np.nan, None, np.inf)

#     F = np.array([[p[2], p[3], p[4], p[5]] for p in cand], dtype=float)
#     mask = pareto_filter_nd(F)
#     P = [cand[i] for i in range(len(cand)) if mask[i]]
#     Fp = np.array([[p[2], p[3], p[4], p[5]] for p in P], dtype=float)
#     if diag: diag.log("STAR","pareto", kept=len(P), removed=len(cand)-len(P))

#     print("Fp[0]:",Fp[0])
    
#     # print("Fp[1]:",Fp[1])
    
    
#     z = np.min(Fp, axis=0)
#     s = np.maximum(np.ptp(Fp, axis=0), 1e-12)
#     W = np.ones(4)
#     dist = np.max(W * np.abs((Fp - z)/s), axis=1)
#     k = int(np.argmin(dist))
#     ev, eh = P[k][0], P[k][1]
#     fvec = tuple(Fp[k].tolist())
#     if diag:
#         diag.log("STAR","repr", ev=ev, eh=eh, f=fvec, dist=float(dist[k]))
        
#     if return_all:
#         # return the full small front (ev, eh, f1..f4) and the representative point
#         return {"front": [(p[0],p[1],p[2],p[3],p[4],p[5]) for p in P],
#                 "best":  (ev, eh, fvec, float(dist[k]))}
#     else:
#         # return representative point (ev, eh, f_vec, dist)
#         return (ev, eh, fvec, float(dist[k]))
def two_obj_on_union(
    Uv,Uh, cVE, cv, cHE, ch, d, cVH, cHH,
    xatol=0, 
    diag=None, 
    axis_tag="SEG",
):
    if not Uv or not Uh:
        if diag: diag.log(axis_tag, "tcheby_empty_union")
        return []

    if len(Uv)>1:
        print(f"Two region Ev:{Uv}")
    if len(Uh)>1:
        print(f"Two region Eh:{Uh}")

    ev_min=1
    ev_max=0
    
    for seg in Uv:
        ev_l=seg[0]
        ev_h=seg[1]
        if ev_min>min(ev_l+xatol,ev_h):
            ev_min=min(ev_l+xatol,ev_h)
        if ev_max<max(ev_h-xatol,ev_l):
            ev_max=max(ev_h-xatol,ev_l)
            
    eh_min=1
    eh_max=0
    for seg in Uh:
        eh_l=seg[0]
        eh_h=seg[1]
        if eh_min>min(eh_l+xatol,eh_h):
            eh_min=min(eh_l+xatol,eh_h)
        if eh_max<max(eh_h-xatol,eh_l):
            eh_max=max(eh_h-xatol,eh_l)

    delta_v_max=1-ev_min
    delta_h_max=1-eh_min
    delta_v_min=1-ev_max
    delta_h_min=1-eh_max

    def get_roots(a,b,c):
        sqrt_d=np.sqrt(b**2-4*a*c)
        return (-b-sqrt_d)/2/a,(-b+sqrt_d)/2/a
    
    pts=[]
      
    R=cHE*(1-eh_min**2)*ch/(eh_min-eh_min**2*ch)-d+2*cHH-2*cVH    
    C=cv

    # directly compute e
    # a=C*(R-cVE)
    # b=-R
    # c=C*cVE
    
    # r1,r2=get_roots(a,b,c)

    # compute delta=1-e
    a=C*(R-cVE)
    b=2*C*(cVE-R)+R
    c=R*(C-1)

    r1,r2=get_roots(a,b,c)
    # if R>cVE:
        
    # if R<1:
    delta_v_max_hr = r2
    # else :
    #     delta_v_max_hr = r2-xatol
    if delta_v_max_hr>=delta_v_max:
        pts.append((ev_min, eh_min))
        return pts
    elif delta_v_max_hr<delta_v_min:
        if diag: diag.log(axis_tag, "ev_empty_from_eh")
        return pts
    # print("aa")
    pts.append((1-delta_v_max_hr, eh_min))
    # print(pts)

    # L=cVE*(1-ev_min**2)*cv/(ev_min-ev_min**2*cv)+d-2*cHH+2*cVH
    # C=ch
    
    # a=C*(L-cHE)
    # b=2*C*(cHE-L)+L
    # c=L*(C-1)

    # r1,r2=get_roots(a,b,c)
    # delta_h_min_vr = r2#-xatol

    # if delta_h_min_vr<=delta_h_max:
    #     print("Sign1")
    #     pts.append((ev_min, eh_min))
    #     return pts
    # elif delta_h_min_vr>delta_h_max:
    #     print("Sign2")
    #     print(f"len of pts:{len(pts)}")
    #     if diag: diag.log(axis_tag, "eh_empty_from_ev")
    #     return pts 

    # pts.append((ev_min, 1-delta_h_max_vr))
    # print("Sign3")
    # print(f"len of pts:{len(pts)}")
        
    return pts

def inner_star_front(
    # geometric constants
    cVE: float, cHE: float,
    alpha1_VE: float, alpha0_HE: float,
    d34: float, cHH: float, cVH: float,
    # within‑axis base feasible segments (VE single segment; HE can be multiple to accommodate “arrangement” analytical clipping)
    Ev_base: Tuple[float,float] | List[Tuple[float,float]],
    Eh_base: Tuple[float,float] | List[Tuple[float,float]],
    # within‑axis feasibility and objectives
    # ok_VE: Callable[[float], bool],
    # ok_HE: Callable[[float], bool],
    f1_VE: Callable[[float], float],
    f2_VE: Callable[[float], float],
    f3_HE: Callable[[float], float],
    f4_HE: Callable[[float], float],
    # parameters
    Nv: int = 25, Nh: int = 25, xatol: float = 1e-6,
    return_all: bool = False,
    diag = None
):
    cv = np.cos(alpha1_VE)
    ch = np.cos(alpha0_HE)

    # EvU = _as_union(Ev_base)
    # EhU = _as_union(Eh_base)
    EvU = Ev_base
    EhU = Eh_base
    # print(Ev_base)
    # print(Eh_base)
    if diag:
        diag.log("VE", "union_in", segs=EvU, Nv=Nv)
        diag.log("HE", "union_in", segs=EhU, Nh=Nh)
    if not EvU:     
        if diag: diag.log("VE","union_empty_at_entry"); 
        return (np.nan, np.nan, None, np.inf)
    if not EhU:
        if diag: diag.log("HE","union_empty_at_entry"); 
        return (np.nan, np.nan, None, np.inf)

    cand = []

    # —— Direction 1: fix e_v, coupling‑clip HE union → two‑objective small front (HE) ——
    # ev_nodes = cheb_nodes_union(EvU, Nv, include_ends=True)
    # print(EhU) 
    # for segs_ev in EvU:
    #     segs_eh = []
    #     for seg in EhU:
    #         sub = eh_intervals_given_ev(ev, cVE, cv, cHE, ch, d34, cHH, cVH, seg, diag=diag)
    #         if sub: segs_eh.extend(sub)
    #     # EhCouple = _as_union(segs_eh)
    #     EhCouple = segs_eh
    #     if not EhCouple:
    #         if diag: diag.log("HE","no_eh_after_coupling", ev=ev)
    #         continue
    pts = two_obj_on_union(EvU, EhU, cVE, cv, cHE, ch, d34, cVH, cHH,
                            xatol=xatol, diag=diag, axis_tag="VE-HE")
        
    for (ev, eh) in pts:
        f1v=f1_VE(ev)
        f2v=f2_VE(ev)
        f3h=f3_HE(eh)
        f4h=f4_HE(eh)
        cand.append((ev, eh, f1v, f2v, f3h, f4h))

    if not cand:
        if diag: diag.log("STAR","empty_front")
        return (np.nan, np.nan, None, np.inf)
    
    # print(cand)
    # print(EvU, EhU, cVE, cv, cHE, ch, d34, cVH, cHH)
    F = np.array([[p[2], p[3], p[4], p[5]] for p in cand], float)
    mask = pareto_filter_nd(F)
    P = [cand[i] for i in range(len(cand)) if mask[i]]
    Fp = np.array([[p[2], p[3], p[4], p[5]] for p in P], float)
    if diag: diag.log("STAR","pareto", kept=len(P), removed=len(cand)-len(P))

    z = np.min(Fp, axis=0)
    s = np.maximum(np.ptp(Fp, axis=0), 1e-12)
    W = np.ones(4)
    dist = np.max(W * np.abs((Fp - z)/s), axis=1)
    k = int(np.argmin(dist))
    ev, eh = P[k][0], P[k][1]
    fvec = tuple(Fp[k].tolist())
    if diag: diag.log("STAR","repr", ev=ev, eh=eh, f=fvec, dist=float(dist[k]))

    if return_all:
        return {"front": [(p[0],p[1],p[2],p[3],p[4],p[5]) for p in P],
                "best":  (ev, eh, fvec, float(dist[k]))}
    else:
        return (ev, eh, fvec, float(dist[k]))
    
    # f1 = np.max(10*1e-6*f1v, -0.88*1.24*1e-10/f2v)
    # f2 = np.max(100*1e-6*f3h, -0.88*1.24*1e-10/f4h)

    

    # # —— Direction 2: fix e_h, coupling‑clip VE union → two‑objective small front (VE) ——
    # eh_nodes = cheb_nodes_union(EhU, Nh, include_ends=True)
    # # print(EvU)
    # for eh in eh_nodes:
    #     segs_ev = []
    #     for seg in EvU:
    #         sub = ev_intervals_given_eh(eh, cVE, cv, cHE, ch, d34, cHH, cVH, seg, diag=diag)
    #         if sub: segs_ev.extend(sub)
    #     # EvCouple = _as_union(segs_ev)
    #     EvCouple = segs_ev
    #     if not EvCouple:
    #         if diag: diag.log("VE","no_ev_after_coupling", eh=eh)
    #         continue
            
    #     f3_HEr=f3_HE(eh)
    #     f4_HEr=f4_HE(eh)
        
    #     pts = two_obj_tcheby_on_union(EvCouple, f1_VE, f2_VE,
    #                                   xatol=xatol, diag=diag, axis_tag="VE")
    #     for (ev, f1, f2) in pts:
    #         cand.append((ev, eh, f1, f2, f3_HEr, f4_HEr))

    # if diag: diag.log("STAR","cand_count", n=len(cand))
    # if not cand:
    #     if diag: diag.log("STAR","empty_front")
    #     return (np.nan, np.nan, None, np.inf)
    
    # 4‑objective Pareto and representative point (Tcheby to ideal point)
    # F = np.array([[p[2], p[3], p[4], p[5]] for p in cand], float)
    # mask = pareto_filter_nd(F)
    # P = [cand[i] for i in range(len(cand)) if mask[i]]
    # Fp = np.array([[p[2], p[3], p[4], p[5]] for p in P], float)
    # if diag: diag.log("STAR","pareto", kept=len(P), removed=len(cand)-len(P))

    # z = np.min(Fp, axis=0)
    # s = np.maximum(np.ptp(Fp, axis=0), 1e-12)
    # W = np.ones(4)
    # dist = np.max(W * np.abs((Fp - z)/s), axis=1)
    # k = int(np.argmin(dist))
    # ev, eh = P[k][0], P[k][1]
    # fvec = tuple(Fp[k].tolist())
    # if diag: diag.log("STAR","repr", ev=ev, eh=eh, f=fvec, dist=float(dist[k]))

    # if return_all:
    #     return {"front": [(p[0],p[1],p[2],p[3],p[4],p[5]) for p in P],
    #             "best":  (ev, eh, fvec, float(dist[k]))}
    # else:
    #     return (ev, eh, fvec, float(dist[k]))

def inner_star_front_fwhm(
    # geometric constants
    cVE: float, cHE: float,
    alpha1_VE: float, alpha0_HE: float,
    d34: float, cHH: float, cVH: float,
    # within‑axis base feasible segments (VE single segment; HE can be multiple to accommodate “arrangement” analytical clipping)
    Ev_base: Tuple[float,float] | List[Tuple[float,float]],
    Eh_base: Tuple[float,float] | List[Tuple[float,float]],
    # within‑axis feasibility and objectives
    # ok_VE: Callable[[float], bool],
    # ok_HE: Callable[[float], bool],
    f1_VE: Callable[[float], float],
    f2_VE: Callable[[float], float],
    f3_HE: Callable[[float], float],
    f4_HE: Callable[[float], float],
    # parameters
    xatol: float = 1e-6,
    diag = None
):
    cv = np.cos(alpha1_VE)
    ch = np.cos(alpha0_HE)

    # EvU = _as_union(Ev_base)
    # EhU = _as_union(Eh_base)
    EvU = Ev_base
    EhU = Eh_base
    # print(Ev_base)
    # print(Eh_base)
    if diag:
        diag.log("VE", "union_in", segs=EvU)
        diag.log("HE", "union_in", segs=EhU)
    if not EvU:     
        if diag: diag.log("VE","union_empty_at_entry"); 
        return (np.nan, np.nan, None, np.inf)
    if not EhU:
        if diag: diag.log("HE","union_empty_at_entry"); 
        return (np.nan, np.nan, None, np.inf)

    # cand = []

    # —— Direction 1: fix e_v, coupling‑clip HE union → two‑objective small front (HE) ——
    # ev_nodes = cheb_nodes_union(EvU, Nv, include_ends=True)
    # print(EhU) 
    # for segs_ev in EvU:
    #     segs_eh = []
    #     for seg in EhU:
    #         sub = eh_intervals_given_ev(ev, cVE, cv, cHE, ch, d34, cHH, cVH, seg, diag=diag)
    #         if sub: segs_eh.extend(sub)
    #     # EhCouple = _as_union(segs_eh)
    #     EhCouple = segs_eh
    #     if not EhCouple:
    #         if diag: diag.log("HE","no_eh_after_coupling", ev=ev)
    #         continue
    pts = two_obj_on_union(EvU, EhU, cVE, cv, cHE, ch, d34, cVH, cHH,
                            xatol=xatol, diag=diag, axis_tag="VE-HE")

    if not pts:
        if diag: diag.log("STAR","empty_front")
        return (np.nan, np.nan, None, np.inf)
        
    ev = pts[0][0]
    eh = pts[0][1]
    # for (ev, eh) in pts:
    f1v=f1_VE(ev)
    f2v=f2_VE(ev)
    f3h=f3_HE(eh)
    f4h=f4_HE(eh)

    fwhm_v=max(10*1e3*f1v, -0.88*1.24*1e-1/f2v)
    fwhm_h=max(10*1e3*f3h, -0.88*1.24*1e-1/f4h) 

    fvec = tuple([fwhm_v,fwhm_h])
        
        # cand.append((ev, eh, fwhm_v, fwhm_h))

    # if not cand:
    #     if diag: diag.log("STAR","empty_front")
    #     return (np.nan, np.nan, None, np.inf)
    
    # # print(cand)
    # # print(EvU, EhU, cVE, cv, cHE, ch, d34, cVH, cHH)
    # F = np.array([[p[2], p[3]] for p in cand], float)
    # mask = pareto_filter_nd(F)
    # P = [cand[i] for i in range(len(cand)) if mask[i]]
    # Fp = np.array([[p[2], p[3]] for p in P], float)
    # if diag: diag.log("STAR","pareto", kept=len(P), removed=len(cand)-len(P))

    # z = np.min(Fp, axis=0)
    # s = np.maximum(np.ptp(Fp, axis=0), 1e-12)
    # W = np.ones(4)
    # dist = np.max(W * np.abs((Fp - z)/s), axis=1)
    # k = int(np.argmin(dist))
    # ev, eh = P[k][0], P[k][1]
    # fvec = tuple(Fp[k].tolist())
    # if diag: diag.log("STAR","repr", ev=ev, eh=eh, f=fvec, dist=float(dist[k]))

    # if return_all:
    #     return {"front": [(p[0],p[1],p[2],p[3]) for p in P],
    #             "best":  (ev, eh, fvec, float(dist[k]))}
    # else:
    
    return (ev, eh, fvec, 0)