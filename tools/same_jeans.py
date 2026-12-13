"""Give every sim the same jeans drape, so the eye goes to the tee.

Runs on packed fit data (after pack_fit.py, before fix_jeans.py). The jeans are graded
one size per build, so for each build one clean sim's jeans (SOURCE size and height) are
scaled to every other avatar: height by body height (floor stays on the floor), width
and depth by the leg width/depth at knee level. Then run fix_jeans.py to tuck them
under the tee and out of the skin.  Usage: python tools/same_jeans.py fit
"""
import base64, json, sys
from pathlib import Path
import numpy as np

SOURCE_SIZE, SOURCE_H = '', 180  # M, 180 cm

def load(fit, suf):
    m = json.loads((fit / f'fitmeta{suf}.json').read_text())
    txt = (fit / f'fitdata{suf}.json').read_text()
    buf = base64.b64decode(txt[txt.index(':"') + 2:txt.rindex('"')])
    return m, buf

def deq(m, raw, n):
    return np.array(m['qmin']) + (np.frombuffer(raw, '<i2', n * 3).reshape(-1, 3) + 32768.) * np.array(m['qscale'])

def frame(b):
    floor, H = b[:, 1].min(), np.ptp(b[:, 1])
    knee = b[np.abs(b[:, 1] - (floor + 0.3 * H)) < 1.5]
    return floor, H, knee[:, [0, 2]].mean(0), np.ptp(knee[:, [0, 2]], 0)

def main(fit):
    fit = Path(fit)
    ms, bs = load(fit, SOURCE_SIZE)
    src = {}
    for b in ms['builds']:
        k = f'{b}_{SOURCE_H}'; f = ms['jeans']['files'][k]
        ab = (fit / ms['jeans']['dir'] / f['name']).read_bytes()
        P = deq(ms, ab, f['count'])
        I = np.frombuffer(ab, '<u2', f['tris'] * 3, -(-f['count'] * 6 // 4) * 4)
        body = deq(ms, bs[ms['layout']['bPos'][k]:], ms['bCount'])
        src[b] = (P, I, frame(body))
    for suf in ('_S', '', '_L'):
        m, buf = load(fit, suf); qmin, qs = np.array(m['qmin']), np.array(m['qscale'])
        for k, f in m['jeans']['files'].items():
            P, I, (fl0, H0, c0, w0) = src[k.split('_')[0]]
            fl1, H1, c1, w1 = frame(deq(m, buf[m['layout']['bPos'][k]:], m['bCount']))
            Q = P.copy()
            Q[:, 1] = fl1 + (P[:, 1] - fl0) * H1 / H0
            Q[:, [0, 2]] = c1 + (P[:, [0, 2]] - c0) * (w1 / w0)
            q = (np.round((Q - qmin) / qs) - 32768).clip(-32768, 32767).astype('<i2').tobytes()
            data = q + b'\0' * ((-len(q)) % 4) + I.astype('<u2').tobytes()
            (fit / m['jeans']['dir'] / f['name']).write_bytes(data)
            f.update(count=len(P), tris=len(I) // 3, bytes=len(data))
        (fit / f'fitmeta{suf}.json').write_text(json.dumps(m, separators=(',', ':')))
        print(f'size {suf or "_M"}: {len(m["jeans"]["files"])} sims re-dressed')

if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'fit')
