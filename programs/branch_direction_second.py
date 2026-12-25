#!/usr/bin/env python3
"""Direction of the branch off Kerr, second program. It shares no code, basis, frame or formula for c3 with branch_direction.py.
Floating point, no error bounds. Units: horizon radius 1, spin parameter s, a/M = 2 s/(1+s^2), mu = (m r_+)^2.
1. The threshold mode h from the WEAK form B(h,h') = int (D_c h_ab D^c h'^ab - 2 R_acbd h^cd h'^ab) = -mu int h.h', with radial functions
   exp(-k z) Laguerre_n(2 k z), z = r - 1, in the frame of the zero angular momentum observers. The coefficients of the mode fall like
   exp(-2 sqrt(2 k n)), because it is singular at r = 0, at the distance 1 from the horizon, and like |(k-m)/(k+m)|^n, because it decreases
   like exp(-m r) (m in units of 1/r_+). So k = 2 m r_+ is used, with m r_+ from a coarse run (14 x 3 functions, k = 1). With k = 1 and with
   k = m r_+ the static test failed: errors 1.0e-4 and 3.8e-4, limit 5e-5; the first formula explains
   both. No limit was changed.
2. c3 = 6 times the coefficient of x^3 of the ACTION W(x) = - int sqrt|g| (R - (R_ab R^ab - R^2/2)/mu), g = K + x h, by exact truncated power
   series in x. The Ricci tensor comes from a 2+2 block formula, without Christoffel symbols of the four-metric.
3. The same with h + (Lie derivative of K along a regular decaying vector field): c3 must not change.
Tests: the coefficients of x and x^2 vanish; spin 0 against the rigorous values of the static paper, with 20, 26, 32 radial functions; gauge; the point where c3 = 0; the
numbers c3/N^(3/2), which do not depend on the normalisation of h, against the first program.
Control: with 1.9 in place of 2 in front of the curvature the coefficient of x^2 must not vanish and the static test has to fail."""
import sys, time
import numpy as np
from numpy.polynomial import laguerre as La, legendre as Le

# ---- truncated power series in (x; dr, du): x-degree <= 3, degree in (dr, du) <= 3 ----
MON = [(i, j) for d in range(4) for i in range(d, -1, -1) for j in [d - i]]
POS = {m: k for k, m in enumerate(MON)}
TAB = [(p, q, POS[(a[0]+b[0], a[1]+b[1])]) for p, a in enumerate(MON) for q, b in enumerate(MON) if sum(a)+sum(b) <= 3]
NX = 4
class S:
    def __init__(self, c): self.c = c                       # shape (NX, 10, npts)
    @staticmethod
    def const(v, like): c = np.zeros_like(like.c); c[0, 0] = v; return S(c)
    def __add__(self, o): return S(self.c + o.c) if isinstance(o, S) else self + S.const(o, self)
    __radd__ = __add__
    def __neg__(self): return S(-self.c)
    def __sub__(self, o): return self + (-o)
    def __rsub__(self, o): return (-self) + o
    def __mul__(self, o):
        if not isinstance(o, S): return S(self.c*o)
        c = np.zeros_like(self.c)
        nz = [i for i in range(NX) if self.c[i].any()]; mz = [i for i in range(NX) if o.c[i].any()]
        for i in nz:
            for j in mz:
                if i + j < NX:
                    for p, q, r in TAB: c[i+j, r] += self.c[i, p]*o.c[j, q]
        return S(c)
    __rmul__ = __mul__
    def _fun(self, coef):                                    # f(a0 + e) = sum coef_k e^k, e nilpotent of order 7
        a0 = self.c[0, 0]; e = S(self.c.copy()); e.c[0, 0] = 0
        out = S.const(coef(6, a0), self)
        for k in range(5, -1, -1): out = out*e + S.const(coef(k, a0), self)
        return out
    def inv(self): return self._fun(lambda k, a: (-1)**k/a**(k+1))
    def sqrt(self):
        b = [1.0]
        for k in range(1, 7): b.append(b[-1]*(0.5 - k + 1)/k)
        return self._fun(lambda k, a: b[k]*a**(0.5 - k))
    def d(self, w):                                          # derivative with respect to r (w=0) or u (w=1)
        c = np.zeros_like(self.c)
        for (i, j), k in POS.items():
            t = (i+1, j) if w == 0 else (i, j+1)
            if t in POS: c[:, k] = self.c[:, POS[t]]*(t[w])
        return S(c)
    def x(self): c = np.zeros_like(self.c); c[1:] = self.c[:-1]; return S(c)

def kerr(r, u, s):
    """jets of the Kerr metric blocks and of the helpers"""
    n = len(r); z = np.zeros((NX, 10, n))
    R, U = S(z.copy()), S(z.copy()); R.c[0, 0] = r; R.c[0, 1] = 1; U.c[0, 0] = u; U.c[0, 2] = 1
    w = 1 - U*U; Sg = R*R + s*s*(U*U); D = (R - 1)*(R - s*s); Si = Sg.inv(); m2 = 1 + s*s
    tt = m2*(R*Si) - 1; tp = -m2*s*(R*Si*w); pp = w*(R*R + s*s + m2*s*s*(R*Si*w))
    rr = Sg*D.inv(); uu = Sg*w.inv()
    Xi = pp.inv(); om = -tp*Xi; N2 = D*w*Xi
    return dict(R=R, U=U, w=w, Sg=Sg, D=D, tt=tt, tp=tp, pp=pp, rr=rr, uu=uu, om=om, N2=N2, Ri=R.inv())

def basis(k):
    """six tensors, regular on the horizon and the axis, components (tt, tp, pp, rr, ru, uu)"""
    z = S(np.zeros_like(k['R'].c)); om, X, N2 = k['om'], k['pp'], k['N2']
    e33 = [om*om*X, -(om*X), X]                               # X (dphi - om dt)^2
    f = k['D']*k['w']*k['Ri']                                 # Delta sin^2 /r
    return [[-N2, z, z, k['rr'], z, z], [N2*k['D']*k['Ri']*k['Ri'], z, z, z, z, z], e33 + [z, z, k['uu']],
            [k['w']*t for t in e33] + [z, z, z], [z, z, z, z, k['Sg']*k['Ri'], z], [-2*(f*om), f, z, z, z, z]]

def rad(z, nr, kap):
    """Taylor coefficients (0..3) in dr of exp(-kap z) L_n(2 kap z), shape (4, nr, npts)"""
    out = np.zeros((4, nr, len(z))); E = np.exp(-kap*z); y = 2*kap*z
    for n in range(nr):
        e = np.zeros(n+1); e[n] = 1
        dl = [La.lagval(y, La.lagder(e, q))*(2*kap)**q if q <= n else 0*y for q in range(4)]
        f = [1, 1, 2, 6]
        for q in range(4):
            out[q, n] = E*sum(dl[p]/f[p]*(-kap)**(q-p)/f[q-p] for p in range(q+1))
    return out

def ang(u, ny, odd):
    out = np.zeros((4, ny, len(u))); f = [1, 1, 2, 6]
    for m in range(ny):
        e = np.zeros(2*m + odd + 1); e[-1] = 1
        for q in range(4): out[q, m] = Le.legval(u, Le.legder(e, q) if q else e)/f[q]
    return out

def grid(nz, nu, L=2.5):
    a, wa = Le.leggauss(nz); z = L*(1 + a)/(1 - a); wz = wa*2*L/(1 - a)**2
    b, wb = Le.leggauss(2*nu); q = b > 0
    Z, U = np.meshgrid(z, b[q], indexing='ij'); W = np.outer(wz, 2*wb[q])
    k = Z.ravel() < 150
    return Z.ravel()[k], U.ravel()[k], W.ravel()[k]

def frame(k):
    """orthonormal frame E[a, mu, pt] (a = 0..3; mu = t, phi, r, u) from the values"""
    v = lambda t: t.c[0, 0]
    n = len(v(k['R'])); E = np.zeros((4, 4, n)); N = np.sqrt(v(k['N2']))
    E[0, 0] = 1/N; E[0, 1] = v(k['om'])/N; E[3, 1] = 1/np.sqrt(v(k['pp'])); E[1, 2] = 1/np.sqrt(v(k['rr'])); E[2, 3] = 1/np.sqrt(v(k['uu']))
    return E
CMP = [(0, 0), (0, 1), (1, 1), (2, 2), (2, 3), (3, 3)]       # (tt, tp, pp, rr, ru, uu) in the order (t, phi, r, u)

def full(cs, q):
    n = cs[0].c.shape[2]; M = np.zeros((4, 4, n))
    for (a, b), t in zip(CMP, cs): M[a, b] = M[b, a] = t.c[0, q]
    return M

def mode(s, nr, ny, nz, nu, kap, cur=2.0):
    zz, uu, WW = grid(nz, nu); M = B = 0.0; ric = 0.0; nb = 6*nr*ny
    for i in range(0, len(zz), 160):                          # quadrature points in portions (memory)
        m, b, q = blocks(s, nr, ny, kap, zz[i:i+160], uu[i:i+160], WW[i:i+160], cur); M, B, ric = M + m, B + b, max(ric, q)
    ev, V = np.linalg.eig(np.linalg.solve(M, -B))
    big = [i for i in range(nb) if ev[i].real > 0.1 and abs(ev[i].imag) < 1e-6]
    big.sort(key=lambda i: -ev[i].real)
    v = V[:, big[0]].real; v = v/v[np.argmax(abs(v))]
    return ev[big[0]].real, v.reshape(6, nr, ny), [round(float(ev[i].real), 4) for i in big], ric

def blocks(s, nr, ny, kap, z, u, W, cur):
    k = kerr(1 + z, u, s); n = len(z)
    g = [k['tt'], k['tp'], k['pp'], k['rr'], S(np.zeros_like(k['R'].c)), k['uu']]
    # Christoffel symbols and curvature of the background (order of coordinates t, phi, r, u)
    J = {q: full(g, POS[q])*{2: 2 if 2 in q else 1}.get(sum(q), 1) for q in [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]}
    dg = np.zeros((4, 4, 4, n)); ddg = np.zeros((4, 4, 4, 4, n)); dg[2], dg[3] = J[(1, 0)], J[(0, 1)]
    ddg[2, 2], ddg[2, 3], ddg[3, 2], ddg[3, 3] = J[(2, 0)], J[(1, 1)], J[(1, 1)], J[(0, 2)]
    gi = np.linalg.inv(J[(0, 0)].transpose(2, 0, 1)).transpose(1, 2, 0)
    low = 0.5*(np.einsum('bacn->abcn', dg) + np.einsum('cabn->abcn', dg) - dg)       # Gamma_{a bc}
    Gam = np.einsum('aen,ebcn->abcn', gi, low)
    # R_abcd = (1/2)(d_b d_c g_ad + d_a d_d g_bc - d_a d_c g_bd - d_b d_d g_ac) + Gamma_{e bc}Gamma^e_{ad} - Gamma_{e bd}Gamma^e_{ac}
    Rm = 0.5*(np.einsum('bcadn->abcdn', ddg) + np.einsum('adbcn->abcdn', ddg) - np.einsum('acbdn->abcdn', ddg) - np.einsum('bdacn->abcdn', ddg)) \
        + np.einsum('ebcn,eadn->abcdn', low, Gam) - np.einsum('ebdn,eacn->abcdn', low, Gam)
    E = frame(k); eta = np.array([-1., 1, 1, 1])
    RF = np.einsum('aAn,bBn,cCn,dDn,ABCDn->abcdn', E, E, E, E, Rm, optimize=True)
    ric = abs(np.einsum('a,abacn->bcn', eta, RF)).max()
    sq = np.sqrt(W*k['Sg'].c[0, 0])                           # measure Sigma dr du (dtheta sin theta = du)
    bs = basis(k); P = rad(z, nr, kap); nb = 6*nr*ny
    H = np.zeros((nb, 4, 4, n)); DH = np.zeros((nb, 4, 4, 4, n))
    for j in range(6):
        Q = ang(u, ny, 1 if j == 4 else 0)
        b0, br, bu = full(bs[j], 0), full(bs[j], POS[(1, 0)]), full(bs[j], POS[(0, 1)])
        f0 = np.einsum('an,bn->abn', P[0], Q[0]).reshape(nr*ny, n); fr = np.einsum('an,bn->abn', P[1], Q[0]).reshape(nr*ny, n)
        fu = np.einsum('an,bn->abn', P[0], Q[1]).reshape(nr*ny, n); sl = slice(j*nr*ny, (j+1)*nr*ny)
        # covariant derivative of the basis tensor in the frame
        Db = np.zeros((4, 4, 4, n)); Db[2], Db[3] = br, bu
        t = np.einsum('ecan,ebn->cabn', Gam, b0); Db -= t + t.transpose(0, 2, 1, 3)
        F = lambda T: np.einsum('aAn,bBn,ABn->abn', E, E, T, optimize=True)
        b0F = F(b0); DbF = np.einsum('cCn,aAn,bBn,CABn->cabn', E, E, E, Db, optimize=True)
        H[sl] = np.einsum('in,abn->iabn', f0*sq, b0F)
        DH[sl] = np.einsum('in,cabn->icabn', f0*sq, DbF)
        DH[sl, 1] += np.einsum('in,abn->iabn', fr*sq*E[1, 2], b0F); DH[sl, 2] += np.einsum('in,abn->iabn', fu*sq*E[2, 3], b0F)
    e2 = np.einsum('a,b->ab', eta, eta); e3 = np.einsum('a,b,c->abc', eta, eta, eta)
    H1 = H.reshape(nb, -1); M = (H*e2[None, :, :, None]).reshape(nb, -1) @ H1.T
    B = (DH*e3[None, :, :, :, None]).reshape(nb, -1) @ DH.reshape(nb, -1).T
    RH = np.einsum('acbdn,c,d,icdn->iabn', RF, eta, eta, H, optimize=True)
    B -= cur*(RH*e2[None, :, :, None]).reshape(nb, -1) @ H1.T
    return M, B, ric

def ricci_action(q, G, mu):
    """q = (tt, tp, pp), G = (rr, ru, uu) as series: returns sqrt|g| (R - (R_ab R^ab - R^2/2)/mu)"""
    a, b, c = q; e, f, h = G
    dq = -(a*c - b*b); rho2 = dq; iq = (-(c*dq.inv()), b*dq.inv(), -(a*dq.inv()))     # inverse of q, det q = -dq
    dG = e*h - f*f; iG = (h*dG.inv(), -(f*dG.inv()), e*dG.inv()); srt = (dq*dG).sqrt()
    qm = [[a, b], [b, c]]; Q = [[iq[0], iq[1]], [iq[1], iq[2]]]; Gm = [[e, f], [f, h]]; I = [[iG[0], iG[1]], [iG[1], iG[2]]]
    dqm = [[[qm[A][B].d(w) for B in (0, 1)] for A in (0, 1)] for w in (0, 1)]
    # K_w = q^-1 d_w q
    K = [[[Q[A][0]*dqm[w][0][B] + Q[A][1]*dqm[w][1][B] for B in (0, 1)] for A in (0, 1)] for w in (0, 1)]
    # mixed components R^A_B = -(1/2)(1/sqrt|g|) d_i( sqrt|g| gamma^ij K_j )
    RA = [[None]*2 for _ in (0, 1)]
    for A in (0, 1):
        for B in (0, 1):
            fl = [srt*(I[w][0]*K[0][A][B] + I[w][1]*K[1][A][B]) for w in (0, 1)]
            RA[A][B] = -0.5*((fl[0].d(0) + fl[1].d(1))*srt.inv())
    # orbit space
    Ga = [[[0.5*sum((I[i][l]*(Gm[l][j].d(k) + Gm[l][k].d(j) - Gm[j][k].d(l)) for l in (1,)), I[i][0]*(Gm[0][j].d(k) + Gm[0][k].d(j) - Gm[j][k].d(0)))
            for k in (0, 1)] for j in (0, 1)] for i in (0, 1)]
    lr = [0.5*(dq.d(w)*dq.inv()) for w in (0, 1)]
    def riem(l):                                              # R^l_{101} of the orbit space
        return Ga[l][1][1].d(0) - Ga[l][0][1].d(1) + Ga[l][0][0]*Ga[0][1][1] + Ga[l][0][1]*Ga[1][1][1] - Ga[l][1][0]*Ga[0][0][1] - Ga[l][1][1]*Ga[1][0][1]
    R0101 = Gm[0][0]*riem(0) + Gm[0][1]*riem(1); Gk = R0101*dG.inv()        # Gauss curvature
    Rij = [[None]*2 for _ in (0, 1)]
    for i in (0, 1):
        for j in (0, 1):
            tr = sum((K[i][A][B]*K[j][B][A] for A, B in ((0, 1), (1, 0), (1, 1))), K[i][0][0]*K[j][0][0])
            Rij[i][j] = Gk*Gm[i][j] - (lr[i].d(j) - Ga[0][i][j]*lr[0] - Ga[1][i][j]*lr[1]) - 0.25*tr
    Rm = [[I[i][0]*Rij[0][j] + I[i][1]*Rij[1][j] for j in (0, 1)] for i in (0, 1)]
    sc = RA[0][0] + RA[1][1] + Rm[0][0] + Rm[1][1]
    r2 = RA[0][0]*RA[0][0] + RA[1][1]*RA[1][1] + 2*(RA[0][1]*RA[1][0]) + Rm[0][0]*Rm[0][0] + Rm[1][1]*Rm[1][1] + 2*(Rm[0][1]*Rm[1][0])
    return srt*sc, srt*(r2 - 0.5*(sc*sc))

def cubic(s, mu0, c, kap, nz, nu, gauge=0.0):
    z, u, W = grid(nz, nu); k = kerr(1 + z, u, s); nr, ny = c.shape[1:]; bs = basis(k); P = rad(z, nr, kap)
    h = [S(np.zeros_like(k['R'].c)) for _ in range(6)]
    for j in range(6):
        Q = ang(u, ny, 1 if j == 4 else 0); F = S(np.zeros_like(k['R'].c))
        for (a, b), p in POS.items(): F.c[0, p] = np.einsum('ab,an,bn->n', c[j], P[a], Q[b])
        h = [x + F*t for x, t in zip(h, bs[j])]
    v = lambda t: t.c[0, 0]; sig = W*v(k['Sg'])
    q = [k['tt'], k['tp'], k['pp']]; G = [k['rr'], S(np.zeros_like(k['R'].c)), k['uu']]
    Hm, Km = full(h, 0).transpose(2, 0, 1), full(q + G, 0).transpose(2, 0, 1); mix = np.linalg.solve(Km, Hm)
    N = (sig*np.einsum('nab,nba->n', mix, mix)).sum(); tr = abs(np.einsum('naa->n', mix)).max()
    if gauge:                                                 # Lie derivative along xi = Delta f d_r + (1-u^2) u f~ d_u
        E = S(np.zeros_like(k['R'].c))
        ex = np.exp(-1.1*z); E.c[0, 0], E.c[0, 1], E.c[0, 3], E.c[0, 6] = ex, -1.1*ex, 0.605*ex, -1.1**3/6*ex
        assert MON[1] == (1, 0) and MON[3] == (2, 0) and MON[6] == (3, 0)
        xi = [gauge*(k['D']*E*(1 + 0.7*(k['U']*k['U']))), gauge*(k['w']*k['U']*E*(k['R'] - 0.4))]
        li = [xi[0]*t.d(0) + xi[1]*t.d(1) for t in q + G]
        li[3] = li[3] + 2*(G[0]*xi[0].d(0)); li[5] = li[5] + 2*(G[2]*xi[1].d(1)); li[4] = G[0]*xi[0].d(1) + G[2]*xi[1].d(0)
        h = [a + b for a, b in zip(h, li)]
    qq = [a + b.x() for a, b in zip(q, h[:3])]; GG = [a + b.x() for a, b in zip(G, h[3:])]
    L1, L2 = ricci_action(qq, GG, mu0)
    w1 = [-(W*L1.c[i, 0]).sum() for i in range(NX)]; w2 = [(W*L2.c[i, 0]).sum()/mu0 for i in range(NX)]
    return N, 6*(w1[3] + w2[3]), [w1[i] + w2[i] for i in range(3)], tr, abs(W*L1.c[0, 0]).max()

def horizon(s, c, kap):
    """average over the horizon of g_perp^ab h_ab (first basis tensor: 1 + 1 = 2 times its coefficient; the others vanish there)"""
    uu, wu = Le.leggauss(24); z = np.zeros(24); nr, ny = c.shape[1:]
    F = np.einsum('ab,an,bn->n', c[0], rad(z, nr, kap)[0], ang(uu, ny, 0)[0])
    return (wu/2*2*F).sum()                                   # area element (1+s^2) du is constant

# s, c3/N^(3/2) of the first program (22 x 5 polynomials)
FIRST = [(0.0, -0.357628), (0.3, -0.244125), (0.5, 0.117092), (0.6, 0.548150), (0.7, 1.376520)]

if __name__ == '__main__':
    t0, bad, nr, ny = time.time(), [], 32, 5

    def check(name, ok):
        if not ok:
            bad.append(name); print('   FAILED: ' + name)

    def one(s, cur=2.0, nr=nr):
        kap = 2*mode(s, 14, 3, 52, 11, 1.0, cur)[0]**.5
        mu, c, big, ric = mode(s, nr, ny, 3*nr + 10, 2*ny + 5, kap, cur)
        N, c3, low, tr, _ = cubic(s, mu, c, kap, 4*nr + 10, 2*ny + 8)
        return mu, c, big, ric, N, c3, low, tr, kap
    print('a/M     m r_+     m M       c3/N^1.5   dE/dln mu   change of c3 with the gauge   coefficients of x, x^2')
    for s, ref in FIRST:
        mu, c, big, ric, N, c3, low, tr, kap = one(s)
        c3g = cubic(s, mu, c, kap, 4*nr + 10, 2*ny + 8, 0.6)[1]
        slope = -0.25*mu*N/c3*horizon(s, c, kap)
        print('%.4f  %.6f  %.6f  %+.6f  %+.5f    %+.1e   %.1e %.1e' % (2*s/(1+s*s), mu**.5, mu**.5*(1+s*s)/2, c3/N**1.5, 2*slope, c3g - c3, low[1], low[2]), flush=True)
        check('Ricci tensor, trace, first and second order at s = %.1f' % s, ric < 1e-7 and tr < 1e-3 and abs(low[1]) < 1e-8 and abs(low[2]) < 5e-6)
        check('gauge at s = %.1f' % s, abs(c3g - c3) < 3e-3*abs(c3))
        check('agreement with the first program at s = %.1f' % s, abs(c3/N**1.5 - ref) < 2e-3*abs(ref) and N > 0 and len(big) == 1)
        if s == 0:
            k = mu**.5/96*N**3/c3**2
            print('   spin 0: d/(mu-mu0) = %.6f (rigorous: -0.73597 to -0.73595), k = %.6f (rigorous: 0.0713 to 0.0714)' % (slope, k))
            check('static slope', abs(slope + 0.73596) < 5e-5); check('static coefficient k', 0.0713 < k < 0.0714)
            q = []
            for n in (20, 26):
                mu, c, big, ric, N, c3, low, tr, kap = one(0.0, 2.0, n); q.append(-0.25*mu*N/c3*horizon(0.0, c, kap))
            d1, d2 = abs(q[0] - slope), abs(q[1] - slope)
            print('   spin 0 with 20, 26, 32 radial functions: %.7f %.7f %.7f' % (q[0], q[1], slope))
            check('convergence at spin 0', d1 < 5e-4 and d2 < 5e-5 and (d2 < d1/3 or d2 < 2e-6))
    p = []
    for s in (0.4565, 0.4580):
        mu, _, _, _, N, c3, _, _, _ = one(s); p.append((s, c3/N**1.5, mu))
    (a, fa, ma), (b, fb, mb) = p; z = b - fb*(b - a)/(fb - fa); mz = mb + (z - b)*(mb - ma)/(b - a)
    print('c3 = 0 (linear between s = %.4f and %.4f): s = %.6f, a/M = %.6f, m M = %.6f' % (a, b, z, 2*z/(1+z*z), mz**.5*(1+z*z)/2))
    check('point of the reversal', fa < 0 < fb and abs(2*z/(1+z*z) - 0.75631) < 2e-5 and abs(mz**.5*(1+z*z)/2 - 0.62753) < 2e-5)
    mu, c, big, ric, N, c3, low, tr, kap = one(0.0, 1.9)
    q = -0.25*mu*N/c3*horizon(0.0, c, kap)
    print('control, coefficient 1.9: m r_+ = %.6f, coefficient of x^2 = %.1e, d/(mu-mu0) = %.5f, has to be rejected' % (mu**.5, low[2], q))
    check('the control was not rejected', abs(low[2]) > 1e-3 and abs(q + 0.73596) > 1e-3)
    print('time %.0f s' % (time.time() - t0))
    print('RESULT ' + ('ALL CHECKS PASSED' if not bad else 'SOME CHECKS FAILED'))
    sys.exit(1 if bad else 0)
