"""Replace a sim's sleeves with a neighbour sim's sleeves carried onto its arms.

For when CLO left a sleeve hem rolled or folded in one sim (S FULL 150 did). Each sleeve
point of the donor sim moves with the nearest arm skin from the donor body to the target
body; points near the armhole seam blend back to the target's own sleeve, so the seam stays
joined. Works on packed data in place.  Needs numpy and scipy.
Usage: python tools/fix_sleeves.py fit S FULL_150 FULL_160
"""
import base64, json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

K, BLEND = 8, 4.0  # nearest skin points; cm from the bodice over which the fix fades in

def main(fit, size, target, donor):
    fit = Path(fit); suf = '' if size == 'M' else f'_{size}'
    m = json.loads((fit / f'fitmeta{suf}.json').read_text())
    path = fit / f'fitdata{suf}.json'; txt = path.read_text()
    a, z = txt.index(':"') + 2, txt.rindex('"')
    buf = bytearray(base64.b64decode(txt[a:z]))
    qmin, qs, L = np.array(m['qmin']), np.array(m['qscale']), m['layout']
    def get(kind, k, n): return qmin + (np.frombuffer(buf, '<i2', n * 3, L[kind][k]).reshape(-1, 3) + 32768.) * qs
    gT, gD = get('gPos', target, m['gCount']), get('gPos', donor, m['gCount'])
    bT, bD = get('bPos', target, m['bCount']), get('bPos', donor, m['bCount'])
    sl = np.zeros(m['gCount'], bool)
    for name in ('SLEEVE', 'SLEEVE_1'):
        s, e = m['pieces'][name]; sl[s:e] = True
    d, nn = cKDTree(bD).query(gD[sl], K)
    w = 1 / (d + 0.5); w /= w.sum(1, keepdims=True)
    moved = gD[sl] + (w[..., None] * (bT[nn] - bD[nn])).sum(1)
    seam = cKDTree(gT[~sl]).query(gT[sl])[0]          # distance from the bodice
    t = np.clip(seam / BLEND, 0, 1)[:, None]
    new = gT.copy(); new[sl] = (1 - t) * gT[sl] + t * moved
    q = (np.round((new - qmin) / qs) - 32768).clip(-32768, 32767).astype('<i2').tobytes()
    o = L['gPos'][target]; buf[o:o + len(q)] = q
    path.write_text(txt[:a] + base64.b64encode(bytes(buf)).decode() + txt[z:])
    print(f'{size} {target}: sleeves replaced from {donor} ({sl.sum()} points)')

if __name__ == '__main__':
    main(*sys.argv[1:])
