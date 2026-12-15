#!/usr/bin/env python3
"""Pack CLO3D GLB exports of the fitted tee into the fit viewer's data files.

Usage:
  python3 tools/pack_fit.py --size L --glb-dir ~/Downloads --out fit/
  python3 tools/pack_fit.py --size M --glb-dir ~/Downloads --out fit/ --prefix FIT3

Reads the 27 exports for one size, named {prefix}_H{height}_{SLIM|REG|FULL}_{size}.glb
(prefix FIT2 by default; size M may also be named without the suffix), checks them,
and writes
  fit/fitmeta_{size}.json and fit/fitdata_{size}.json
(size M writes fitmeta.json and fitdata.json, the names the live page uses).

FIT3 exports also carry the jeans the avatar wears. Every mesh that is not a tee
piece or part of the avatar is taken as jeans. The jeans are re-meshed by CLO in
every sim (their pattern is graded per build and lengthened per height), so they
cannot be blended like the tee. Each sim's jeans are welded into one mesh,
simplified by vertex clustering (JEANS_CELL cm) and written on their own to
  fit/jeans_{size}/{BUILD}_{height}.bin
which the viewer loads only for the sim nearest the shopper.

Checks, any of which stops the run:
  * every height x build export is present
  * the garment mesh is identical in every export (a graded size meshed
    differently in another CLO file is remapped through its flat pattern)
  * the avatar mesh is identical, so the viewer can blend between exports
  * avatar height in each export is within 1 cm of the height in its name
  * the flat pattern (GLB UVs, in mm) matches the GRADED SPEC for this size:
    chest/hem (front width x 2), front length, sleeve length

Needs Python 3.8+ and numpy only.
"""
import argparse, base64, json, os, re, struct, sys
import numpy as np

HEIGHTS = [150, 160, 170, 175, 180, 185, 190, 195, 200]
BUILDS = ['SLIM', 'REG', 'FULL']
BUILD_BODY = {'chest': [89.0, 96.52, 106.0], 'waist': [74.0, 82.55, 96.0], 'hip': [89.0, 95.25, 103.0]}
PIECES = ['FRONT', 'BACK', 'SLEEVE', 'SLEEVE_1', 'NECK RIB']
FABRIC = 'Cotton single jersey 220 gsm'
# GRADED SPEC sheet (FITTED TEE), columns as labelled. cm.
GRADED = {
    'S': {'chest_garment': 98.0, 'length': 62.0, 'sleeve': 18.0},
    'M': {'chest_garment': 103.0, 'length': 64.0, 'sleeve': 19.0},
    'L': {'chest_garment': 108.0, 'length': 66.0, 'sleeve': 20.0},
}
TOL = {'chest_garment': 1.0, 'length': 1.0, 'sleeve': 0.5}  # GRADED SPEC TOL +/-
HEIGHT_TOL = 1.0
STRAIN_MIN, STRAIN_STEP = -20.0, 0.5  # byte = (strain% - MIN) / STEP
AVATAR_PARTS = {'body', 'eye_L', 'eye_R', 'eyelash_L', 'eyelash_R', 'tooth', 'Obj_Avatar_Shape'}
MH_BODY = 'Obj_Avatar_Shape'  # MakeHuman avatar (CC0) as imported into CLO
ANCHOR_Z = -50.0  # cm; the MakeHuman CLO_IMPORT OBJs carry a 1 cm ball on the floor behind the body
JEANS_CELL = 0.6  # cm, vertex clustering cell for the jeans
JEANS_COLOUR = '#404042'
JEANS_TOP = 0.563  # waistband top as a share of body height (jojo's low-waist anchor)

# ---------------------------------------------------------------- GLB reading
_CT = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}
_NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}

class Glb:
    def __init__(self, path):
        b = open(path, 'rb').read()
        if b[:4] != b'glTF':
            raise ValueError(f'{path}: not a GLB file')
        clen = struct.unpack('<I', b[12:16])[0]
        self.j = json.loads(b[20:20 + clen])
        o = 20 + clen
        blen = struct.unpack('<I', b[o:o + 4])[0]
        self.bin = b[o + 8:o + 8 + blen]
        self.world = {}
        def walk(i, parent):
            self.world[i] = parent @ _local(self.j['nodes'][i])
            for c in self.j['nodes'][i].get('children', []):
                walk(c, self.world[i])
        for r in self.j['scenes'][self.j.get('scene', 0)]['nodes']:
            walk(r, np.eye(4))

    def acc(self, i):
        a = self.j['accessors'][i]
        bv = self.j['bufferViews'][a['bufferView']]
        n, dt = _NC[a['type']], np.dtype(_CT[a['componentType']])
        off = bv.get('byteOffset', 0) + a.get('byteOffset', 0)
        stride = bv.get('byteStride')
        if stride and stride != dt.itemsize * n:
            raw = np.frombuffer(self.bin, np.uint8, a['count'] * stride, off).reshape(a['count'], stride)
            arr = np.ascontiguousarray(raw[:, :dt.itemsize * n]).view(dt)
        else:
            arr = np.frombuffer(self.bin, dt, a['count'] * n, off)
        return arr.reshape(a['count'], n) if n > 1 else arr

    def node(self, name):
        hits = [i for i, n in enumerate(self.j['nodes']) if n.get('name') == name and 'mesh' in n]
        if len(hits) != 1:
            raise ValueError(f'expected one mesh node named {name!r}, found {len(hits)}')
        return hits[0]

    def mesh(self, ni):
        """World-space positions (cm), uvs, triangle indices for a mesh node (skin applied)."""
        n = self.j['nodes'][ni]
        prims = self.j['meshes'][n['mesh']]['primitives']
        a = prims[0]['attributes']
        if any(p['attributes'].get('POSITION') != a['POSITION'] for p in prims):
            raise ValueError(f"{n.get('name')}: primitives do not share vertices")
        P = self.acc(a['POSITION']).astype(float)
        if 'skin' in n and 'JOINTS_0' in a:
            sk = self.j['skins'][n['skin']]
            ib = self.acc(sk['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1)
            mats = np.stack([self.world[jn] @ ib[k] for k, jn in enumerate(sk['joints'])])
            J = self.acc(a['JOINTS_0']).astype(int)
            W = self.acc(a['WEIGHTS_0']).astype(float)
            Ph = np.c_[P, np.ones(len(P))]
            out = np.zeros((len(P), 3))
            for k in range(4):
                out += W[:, k:k + 1] * np.einsum('nij,nj->ni', mats[J[:, k]], Ph)[:, :3]
            P = out
        else:
            P = (np.c_[P, np.ones(len(P))] @ self.world[ni].T)[:, :3]
        uv = self.acc(a['TEXCOORD_0']).astype(float) if 'TEXCOORD_0' in a else None
        idx = np.concatenate([self.acc(p['indices']).astype(np.int64) for p in prims])
        return P * 100.0, uv, idx

def _local(n):
    if 'matrix' in n:
        return np.array(n['matrix'], float).reshape(4, 4).T
    x, y, z, w = n.get('rotation', [0, 0, 0, 1])
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    T = np.eye(4)
    T[:3, :3] = R * np.array(n.get('scale', [1, 1, 1]))
    T[:3, 3] = n.get('translation', [0, 0, 0])
    return T

# ---------------------------------------------------------------- one export
def read_sim(path):
    g = Glb(path)
    P, U, I, pieces, off = [], [], [], {}, 0
    for name in PIECES:
        p, uv, idx = g.mesh(g.node(name))
        if uv is None:
            raise ValueError(f'{path}: {name} has no UVs (pattern coordinates)')
        pieces[name] = [off, off + len(p)]
        P.append(p); U.append(uv); I.append(idx + off); off += len(p)
    names = {n.get('name') for n in g.j['nodes'] if 'mesh' in n}
    if 'body' in names:
        bp, _, bidx = g.mesh(g.node('body'))
    else:
        bp, _, bidx = g.mesh(g.node(MH_BODY))
        bp, bidx = drop_anchor(bp, bidx)
    jP, jI, off = [], [], 0
    for ni, n in enumerate(g.j['nodes']):
        if 'mesh' in n and n.get('name') not in PIECES and n.get('name') not in AVATAR_PARTS:
            p, _, idx = g.mesh(ni)
            jP.append(p); jI.append(idx + off); off += len(p)
    jeans = (np.concatenate(jP), np.concatenate(jI)) if jP else None
    if jeans is not None:
        jeans = (anchor_jeans(jeans[0], bp), jeans[1])
    return dict(gP=np.concatenate(P), gU=np.concatenate(U), gI=np.concatenate(I),
                pieces=pieces, bP=bp, bI=bidx, jeans=jeans)

def drop_anchor(P, I):
    """Remove the placement ball the MakeHuman CLO_IMPORT OBJs carry (it keeps CLO's
    import re-centring from moving the body) and re-index the triangles."""
    keep = P[:, 2] > ANCHOR_Z
    T = I.reshape(-1, 3)
    T = T[keep[T].all(1)]
    new = np.cumsum(keep) - 1
    return P[keep], new[T].ravel()

def anchor_jeans(P, body):
    """Put every sim's jeans at the same body point: waistband top at JEANS_TOP of body height,
    hem on the floor. CLO placement varies by a few cm between sims; this evens it out."""
    floor, H = body[:, 1].min(), body[:, 1].max() - body[:, 1].min()
    lo, top = P[:, 1].min(), np.percentile(P[:, 1], 99.95)
    a = (floor + JEANS_TOP * H - floor) / (top - lo)
    P = P.copy(); P[:, 1] = floor + (P[:, 1] - lo) * a
    return P

def uv_map(ref, s):
    """Where each ref tee vertex sits on s's tee: (triangle vertex ids, barycentric weights).
    Graded sizes can be meshed differently in each CLO file, but the flat pattern (UVs, mm)
    is the same, so each ref vertex is located on s's pattern piece by piece."""
    tri_ids, bary = np.zeros((len(ref['gP']), 3), np.int64), np.zeros((len(ref['gP']), 3))
    T = s['gI'].reshape(-1, 3)
    for name in PIECES:
        a, z = ref['pieces'][name]
        sa, sz = s['pieces'][name]
        t = T[(T[:, 0] >= sa) & (T[:, 0] < sz)]
        A, B, C = s['gU'][t[:, 0]], s['gU'][t[:, 1]], s['gU'][t[:, 2]]
        v0, v1 = B - A, C - A
        den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
        den = np.where(np.abs(den) < 1e-12, 1e-12, den)
        Q = ref['gU'][a:z]
        for c in range(0, len(Q), 256):
            q = Q[c:c + 256, None, :] - A[None]
            w1 = (q[..., 0] * v1[:, 1] - v1[:, 0] * q[..., 1]) / den
            w2 = (v0[:, 0] * q[..., 1] - q[..., 0] * v0[:, 1]) / den
            w0 = 1 - w1 - w2
            best = np.minimum(np.minimum(w0, w1), w2).argmax(1)  # containing triangle, else the nearest
            r = np.arange(len(best))
            w = np.clip(np.c_[w0[r, best], w1[r, best], w2[r, best]], 0, None)
            tri_ids[a + c:a + c + len(best)] = t[best]
            bary[a + c:a + c + len(best)] = w / w.sum(1, keepdims=True)
    return tri_ids, bary

def simplify(P, I, cell):
    """Vertex clustering: merge vertices in the same cell, drop collapsed or repeated triangles."""
    key = np.floor((P - P.min(0)) / cell).astype(np.int64)
    _, cid = np.unique(key, axis=0, return_inverse=True)
    cid = cid.ravel()
    n = cid.max() + 1
    Q = np.zeros((n, 3)); np.add.at(Q, cid, P)
    Q /= np.bincount(cid, minlength=n)[:, None]
    T = cid[I.reshape(-1, 3)]
    T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 2] != T[:, 0])]
    keep = np.sort(np.unique(np.sort(T, 1), axis=0, return_index=True)[1])
    return Q, T[keep].ravel()

def strain(P, U, I, n):
    """Per-vertex strain %: largest stretch of any edge at the vertex vs the flat pattern."""
    T = I.reshape(-1, 3)
    E = np.r_[T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]
    l3 = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1) * 10.0  # cm -> mm
    l2 = np.linalg.norm(U[E[:, 0]] - U[E[:, 1]], axis=1)          # pattern mm
    s = (l3 / np.maximum(l2, 1e-9) - 1.0) * 100.0
    out = np.full(n, -np.inf)
    for c in (0, 1):
        np.maximum.at(out, E[:, c], s)
    return out

def hem_y(sim):
    """Mean height (cm) of the hem edge of FRONT and BACK (pattern edge with the largest v)."""
    ys = []
    for name in ('FRONT', 'BACK'):
        a, z = sim['pieces'][name]
        v = sim['gU'][a:z, 1]
        ys.append(sim['gP'][a:z][np.abs(v - v.max()) < 0.5, 1])
    return float(np.concatenate(ys).mean())

def pattern_measure(sim):
    """Flat-pattern measurements (cm) from the UVs, which CLO writes in mm."""
    def span(name, axis):
        a, z = sim['pieces'][name]
        u = sim['gU'][a:z, axis]
        return (u.max() - u.min()) / 10.0
    return {'chest_garment': 2 * span('FRONT', 0), 'length': span('FRONT', 1), 'sleeve': span('SLEEVE', 1)}

# ---------------------------------------------------------------- main
def find(glb_dir, size, h, b, prefix='FIT2'):
    names = [f'{prefix}_H{h}_{b}_{size}.glb', f'{prefix}_H{h}_{b}{size}.glb']
    if size == 'M':
        names.append(f'{prefix}_H{h}_{b}.glb')
    for nm in names:
        p = os.path.join(glb_dir, nm)
        if os.path.exists(p):
            return p
    return None

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--size', required=True, choices=sorted(GRADED))
    ap.add_argument('--glb-dir', required=True)
    ap.add_argument('--out', default='fit')
    ap.add_argument('--prefix', default='FIT2', help='export name prefix: FIT2 (tee only) or FIT3 (tee over jeans)')
    ap.add_argument('--check-only', action='store_true', help='run the checks, write nothing')
    args = ap.parse_args()
    size, problems = args.size, []

    paths = {}
    for b in BUILDS:
        for h in HEIGHTS:
            p = find(args.glb_dir, size, h, b, args.prefix)
            if p: paths[(b, h)] = p
            else: problems.append(f'missing export {args.prefix}_H{h}_{b}_{size}.glb')
    if problems:
        sys.exit('\n'.join(['STOP:'] + problems))

    sims, ref, maps = {}, None, {}
    for (b, h), p in paths.items():
        s = read_sim(p)
        tag = os.path.basename(p)
        if ref is None:
            ref = s
        elif s['pieces'] != ref['pieces'] or not np.array_equal(s['gI'], ref['gI']):
            # Same pattern meshed differently (graded sizes in another CLO file): move this
            # sim's tee onto the reference mesh through the flat pattern.
            pm_s, pm_r = pattern_measure(s), pattern_measure(ref)
            if any(abs(pm_s[k] - pm_r[k]) > 0.2 for k in pm_r):
                problems.append(f'{tag}: tee pattern differs from {os.path.basename(paths[("SLIM",150)])}')
            else:
                key = (s['pieces']['NECK RIB'][1], len(s['gI']))
                if key not in maps:
                    maps[key] = uv_map(ref, s)
                    print(f'    {tag}: tee meshed differently, remapped onto the reference mesh by pattern position')
                ids, w = maps[key]
                s['gP'] = (s['gP'][ids] * w[..., None]).sum(1)
                s['gU'], s['gI'], s['pieces'] = ref['gU'], ref['gI'], ref['pieces']
        if ref is not s:
            if len(s['bP']) != len(ref['bP']) or not np.array_equal(s['bI'], ref['bI']):
                problems.append(f'{tag}: avatar mesh differs')
        if (s['jeans'] is None) != (ref['jeans'] is None):
            problems.append(f'{tag}: jeans present in some exports and not others')
        ah = s['bP'][:, 1].max() - s['bP'][:, 1].min()
        if abs(ah - h) > HEIGHT_TOL:
            problems.append(f'{tag}: avatar is {ah:.1f} cm tall, expected {h}')
        pm = pattern_measure(s)
        for k, want in GRADED[size].items():
            if abs(pm[k] - want) > TOL[k]:
                problems.append(f'{tag}: pattern {k} {pm[k]:.1f} cm, GRADED SPEC {size} is {want} (tol {TOL[k]})')
        sims[(b, h)] = s
        print(f'ok  {tag}: avatar {ah:.1f} cm, hem y {hem_y(s):.1f}, '
              f'pattern chest {pm["chest_garment"]:.1f} / length {pm["length"]:.1f} / sleeve {pm["sleeve"]:.1f}')
    if problems:
        sys.exit('\n'.join(['STOP:'] + sorted(set(problems))))
    gCount, bCount = len(ref['gP']), len(ref['bP'])
    if max(gCount, bCount) > 65535:
        sys.exit('STOP: mesh has more than 65535 vertices; the viewer uses 16-bit indices')
    if args.check_only:
        print('All checks passed.'); return

    allP = np.concatenate([np.r_[s['gP'], s['bP']]
                           for s in sims.values()] + [s['jeans'][0] for s in sims.values() if s['jeans'] is not None])
    qmin = allP.min(0); qscale = (allP.max(0) - qmin) / 65535.0
    def q16(P):
        return (np.round((P - qmin) / qscale) - 32768).clip(-32768, 32767).astype('<i2').tobytes()

    buf = bytearray()
    def put(data):
        while len(buf) % 4: buf.append(0)
        o = len(buf); buf.extend(data); return o
    layout = {'gIndex': put(ref['gI'].astype('<u2').tobytes()), 'bIndex': put(ref['bI'].astype('<u2').tobytes()),
              'gPos': {}, 'bPos': {}, 'gStrain': {}}
    notes = {}
    for b in BUILDS:
        for h in HEIGHTS:
            s, k = sims[(b, h)], f'{b}_{h}'
            st = strain(s['gP'], s['gU'], s['gI'], gCount)
            layout['gPos'][k] = put(q16(s['gP']))
            layout['bPos'][k] = put(q16(s['bP']))
            layout['gStrain'][k] = put(np.round((st - STRAIN_MIN) / STRAIN_STEP).clip(0, 255).astype(np.uint8).tobytes())
            notes[k] = {'hem_y': hem_y(s), 'strain_p50': float(np.median(st))}

    jeans = None
    if ref['jeans'] is not None:
        jdir = f'jeans_{size}'
        os.makedirs(os.path.join(args.out, jdir), exist_ok=True)
        jeans = {'dir': jdir, 'colour': JEANS_COLOUR, 'files': {}}
        for (b, h), s in sims.items():
            P, I = simplify(*s['jeans'], JEANS_CELL)
            if len(P) > 65535:
                sys.exit(f'STOP: jeans {b}_{h} still has {len(P)} vertices after simplifying; raise JEANS_CELL')
            name = f'{b}_{h}.bin'
            data = q16(P)
            while len(data) % 4: data += b'\0'
            data += I.astype('<u2').tobytes()
            with open(os.path.join(args.out, jdir, name), 'wb') as f: f.write(data)
            jeans['files'][f'{b}_{h}'] = {'name': name, 'count': len(P), 'tris': len(I) // 3, 'bytes': len(data)}
            print(f'jeans {b}_{h}: {len(s["jeans"][0])} -> {len(P)} vertices, {len(data)/1e6:.2f} MB')

    data_name, meta_name = ('fitdata.json', 'fitmeta.json') if size == 'M' else (f'fitdata_{size}.json', f'fitmeta_{size}.json')
    data_json = '{"b64":"' + base64.b64encode(bytes(buf)).decode() + '"}'
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, data_name), 'w') as f: f.write(data_json)
    meta = {'heights': HEIGHTS, 'builds': BUILDS, **BUILD_BODY,
            'qmin': qmin.tolist(), 'qscale': qscale.tolist(),
            'gCount': gCount, 'gTris': len(ref['gI']) // 3, 'bCount': bCount, 'bTris': len(ref['bI']) // 3,
            'pieces': ref['pieces'], 'layout': layout, 'notes': notes, 'bytes': len(buf),
            'spec': {'size': size, **GRADED[size], 'fabric': FABRIC}, 'jsonBytes': len(data_json)}
    if jeans:
        meta['jeans'] = jeans
    with open(os.path.join(args.out, meta_name), 'w') as f: json.dump(meta, f, separators=(',', ':'))
    print(f'wrote {meta_name} and {data_name} ({len(data_json)/1e6:.1f} MB)')

if __name__ == '__main__':
    main()
