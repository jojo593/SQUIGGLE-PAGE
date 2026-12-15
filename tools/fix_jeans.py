"""Clean up packed jeans meshes so nothing pokes through.

Runs on the packed fit data (fit/fitmeta*.json, fitdata*.json, jeans_*/), after pack_fit.py.
For every sim:
  1. jeans points above the crotch that sit just inside the avatar's skin are pushed out to BODY_GAP cm above it
     (less than 3 cm deep; the avatar showed through at the fly and hips once the jeans were anchored);
     upper-leg points (LEG_FROM to HIP_FROM) the same, one thigh at a time;
  2. jeans points above the tee hem that sit outside the tee are pulled in to TEE_GAP cm
     under it (bits of waistband showed through the tee on fuller builds).
Needs numpy and scipy.  Usage: python tools/fix_jeans.py fit
"""
import base64, json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from same_jeans import torso_legs

BODY_GAP, TEE_GAP, REACH = 0.35, 0.6, 3.0  # cm
LEG_FROM = 0.30  # upper legs from here up to HIP_FROM are pushed out leg by leg
HIP_FROM = 0.44  # only push jeans out of the body above this share of body height (about the crotch)

def vnormals(P, I):
    T = I.reshape(-1, 3)
    n = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    N = np.zeros_like(P)
    for c in range(3):
        np.add.at(N, T[:, c], n)
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)

def outward(P, N, axis):
    r = P[:, [0, 2]] - axis
    flip = (N[:, [0, 2]] * r).sum(1) < 0
    N = N.copy(); N[flip] *= -1
    return N

def push(J, S, N, gap, inside, mask=None, depth=3.0):
    """inside=False: keep J at least gap outside surface S; True: keep J at least gap inside."""
    d, i = cKDTree(S).query(J, distance_upper_bound=REACH)
    ok = np.isfinite(d) if mask is None else np.isfinite(d) & mask
    idx = np.where(ok)[0]; s = i[idx]
    h = ((J[idx] - S[s]) * N[s]).sum(1)
    if inside:
        bad = (h > -gap) & (h < depth); J[idx[bad]] -= (h[bad] + gap)[:, None] * N[s[bad]]
    else:
        bad = (h < gap) & (h > -depth); J[idx[bad]] += (gap - h[bad])[:, None] * N[s[bad]]
    return int(bad.sum())

def main(fit):
    fit = Path(fit)
    for suf in ('_S', '', '_L'):
        m = json.loads((fit / f'fitmeta{suf}.json').read_text())
        txt = (fit / f'fitdata{suf}.json').read_text()
        buf = base64.b64decode(txt[txt.index(':"') + 2:txt.rindex('"')])
        qmin, qs, L, J = np.array(m['qmin']), np.array(m['qscale']), m['layout'], m['jeans']
        deq = lambda q: qmin + (q.reshape(-1, 3).astype(float) + 32768) * qs
        gI = np.frombuffer(buf, '<u2', m['gTris'] * 3, L['gIndex']).astype(np.int64)
        bI = np.frombuffer(buf, '<u2', m['bTris'] * 3, L['bIndex']).astype(np.int64)
        for k, f in J['files'].items():
            g = deq(np.frombuffer(buf, '<i2', m['gCount'] * 3, L['gPos'][k]))
            b = deq(np.frombuffer(buf, '<i2', m['bCount'] * 3, L['bPos'][k]))
            path = fit / J['dir'] / f['name']; ab = path.read_bytes()
            jP = deq(np.frombuffer(ab, '<i2', J['count'] * 3))
            axis = b[(b[:, 1] > jP[:, 1].max() - 20) & (b[:, 1] < jP[:, 1].max())][:, [0, 2]].mean(0)
            bN = outward(b, vnormals(b, bI), axis)
            gN = outward(g, vnormals(g, gI), axis)
            hem = np.percentile(g[:, 1], 1)
            floor, H = b[:, 1].min(), np.ptp(b[:, 1])
            hips = jP[:, 1] > floor + HIP_FROM * H  # legs are left alone: there the nearest skin can be the other leg
            nb = sum(push(jP, b, bN, BODY_GAP, False, hips) for _ in range(2))
            # upper legs: push out of each thigh separately, so the nearest skin is never the other leg
            # (MakeHuman thighs are fuller at the front than the old avatar and showed through)
            cx = np.median(b[b[:, 1] > floor + HIP_FROM * H][:, 0])
            body_ok = np.zeros(len(b), bool); body_ok[torso_legs(b, bI)] = True  # no hands or arms
            for side in (-1, 1):
                bs = (b[:, 1] > floor + LEG_FROM * H) & ((b[:, 0] - cx) * side > 0) & body_ok
                ji = (jP[:, 1] > floor + LEG_FROM * H) & ~hips & ((jP[:, 0] - cx) * side > 0)
                legN = outward(b[bs], bN[bs], b[bs & (b[:, 1] < floor + HIP_FROM * H)][:, [0, 2]].mean(0))
                sub = jP[ji]
                nb += sum(push(sub, b[bs], legN, BODY_GAP, False) for _ in range(2))
                jP[ji] = sub
            # tuck under the tee last: above the hem the tee hides the skin anyway
            nt = sum(push(jP, g, gN, TEE_GAP, True, jP[:, 1] > hem - 1) for _ in range(2))
            q = (np.round((jP - qmin) / qs) - 32768).clip(-32768, 32767).astype('<i2').tobytes()
            path.write_bytes(q + ab[len(q):])
            print(f'{suf or "_M"} {k}: {nb} out of body, {nt} under tee')

if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'fit')
