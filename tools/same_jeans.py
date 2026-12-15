"""Give every sim the same jeans, fitted to each avatar, so they can be blended like the tee.

Runs on packed fit data (after pack_fit.py, before fix_jeans.py). One clean jeans sim
(SOURCE) is carried onto every avatar by deformation transfer: each jeans point moves with
the nearest K avatar skin points (hands and forearms left out). The avatars share one mesh,
so this follows height, build and pose, and every sim's jeans share one mesh too
(jeans_{size}/index.bin; each {BUILD}_{h}.bin holds only int16 positions), which lets
the viewer blend them with the same weights as the tee. Each is then pinned: hem on the
floor, waistband top at JEANS_TOP of body height. Then run fix_jeans.py.
Needs numpy and scipy.  Usage: python tools/same_jeans.py fit SOURCE.bin SOURCE_META.json [SOURCE_KEY]
"""
import base64, json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

K = 12
JEANS_TOP = 0.563  # waistband top at this share of body height, hem on the floor (agreed with jojo, ±2 cm)

def load(fit, suf):
    m = json.loads((fit / f'fitmeta{suf}.json').read_text())
    txt = (fit / f'fitdata{suf}.json').read_text()
    return m, base64.b64decode(txt[txt.index(':"') + 2:txt.rindex('"')])

def deq(m, raw, n, off=0):
    return np.array(m['qmin']) + (np.frombuffer(raw, '<i2', n * 3, off).reshape(-1, 3) + 32768.) * np.array(m['qscale'])

def torso_legs(b, I):
    """Skin points the jeans may follow: everything below the arms' reach, plus the torso band
    without the hands and forearms (separate pieces of mesh in that band)."""
    floor, H = b[:, 1].min(), np.ptp(b[:, 1])
    band = (b[:, 1] > floor + 0.3 * H) & (b[:, 1] < floor + 0.68 * H)
    T = I.reshape(-1, 3); T = T[band[T].all(1)]
    parent = np.arange(len(b))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for a, c in np.r_[T[:, [0, 1]], T[:, [1, 2]]]:
        ra, rc = find(a), find(c)
        if ra != rc: parent[ra] = rc
    roots = np.array([find(i) for i in np.where(band)[0]])
    # the torso is the piece centred on the body; by vertex count the hands can outweigh it
    # (MakeHuman avatars have detailed fingers)
    idx = np.where(band)[0]; cx = np.median(b[idx, 0])
    big = [r for r in np.unique(roots) if (roots == r).sum() > 100]
    main = min(big, key=lambda r: np.abs(b[idx[roots == r], 0] - cx).mean())
    keep = b[:, 1] <= floor + 0.3 * H
    keep[np.where(band)[0][roots == main]] = True
    return np.where(keep)[0]

def main(fit, src_bin, src_meta, src_key='REG_180'):
    fit = Path(fit)
    sm = json.loads(Path(src_meta).read_text()); f = sm['jeans']['files'][src_key]
    ab = Path(src_bin).read_bytes()
    P = deq(sm, ab, f['count']); I = np.frombuffer(ab, '<u2', f['tris'] * 3, -(-f['count'] * 6 // 4) * 4)
    mM, bM = load(fit, '')
    bI = np.frombuffer(bM, '<u2', mM['bTris'] * 3, mM['layout']['bIndex']).astype(np.int64)
    B0 = deq(mM, bM, mM['bCount'], mM['layout']['bPos'][src_key])  # body the source jeans were simmed on
    ok = torso_legs(B0, bI)
    d, nn = cKDTree(B0[ok]).query(P, K)
    w = 1 / (d + 0.5); w /= w.sum(1, keepdims=True); nn = ok[nn]
    for suf in ('_S', '', '_L'):
        m, buf = load(fit, suf); qmin, qs = np.array(m['qmin']), np.array(m['qscale'])
        for k, fj in m['jeans']['files'].items():
            B1 = deq(m, buf, m['bCount'], m['layout']['bPos'][k])
            Q = P + (w[..., None] * (B1[nn] - B0[nn])).sum(1)
            floor, H = B1[:, 1].min(), np.ptp(B1[:, 1])  # pin: hem on the floor, waistband top at JEANS_TOP
            lo, top = Q[:, 1].min(), np.percentile(Q[:, 1], 99.9)
            Q[:, 1] = floor + (Q[:, 1] - lo) * (JEANS_TOP * H) / (top - lo)
            q = (np.round((Q - qmin) / qs) - 32768).clip(-32768, 32767).astype('<i2').tobytes()
            (fit / m['jeans']['dir'] / fj['name']).write_bytes(q)  # positions only; the mesh is shared
            fj.clear(); fj.update(name=f'{k}.bin', bytes=len(q))
        (fit / m['jeans']['dir'] / 'index.bin').write_bytes(I.astype('<u2').tobytes())
        m['jeans'].update(index='index.bin', count=len(P), tris=len(I) // 3)
        (fit / f'fitmeta{suf}.json').write_text(json.dumps(m, separators=(',', ':')))
        print(f'size {suf or "_M"}: 27 sims dressed from {src_key}')

if __name__ == '__main__':
    main(*sys.argv[1:])
