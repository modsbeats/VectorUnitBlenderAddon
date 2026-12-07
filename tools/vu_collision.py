"""
Vector Unit collision mesh (VuCollisionMeshAsset) reader / writer. Pure Python.

Layout (little endian), validated on 202/202 files (exact EOF, byte-exact round trip):

  u32 nVerts ; nVerts x f32[4]  (x,y,z,1.0)
  u32 nIdx   ; u16[nIdx]        (3 per triangle)
  u32 nTri   ; u8[nTri]         per triangle: bits 0-4 = material index, bits 5-7 = edge flags
  u32 nMat   ; nMat x { char[32] name; f32 cos(slope)=0.866025; u16 a; u16 triCount; u16 c; u16 d }
  -- Bullet btQuantizedBvh image --
  f32[4] bvhMin ; f32[4] bvhMax ; f32[4] quantization
  i32 bulletVersion(281) ; i32 curNodeIndex(2n-1) ; u8 useQuantization(1)
  3 x (i32 0, i32 0)                     (leaf/contiguous/quantized-leaf arrays, empty)
  i32 capacity, i32 size (=2n) ; nodes[size] x { u16 min[3]; u16 max[3]; i32 escapeOrTri }
  i32 traversalMode(0)
  i32 capacity, i32 size(k) ; k x subtree { u16 min[3]; u16 max[3]; i32 root; i32 size; i32 pad[3] }
  i32 k
  f32[4] meshMin ; f32[4] meshMax
"""
import struct


class CollisionMesh:
    def __init__(self):
        self.verts = []        # (x,y,z,w)
        self.indices = []
        self.tri_bytes = []
        self.mats = []         # [name, cos, a, count, c, d]
        self.bvh_min = self.bvh_max = self.quant = (0.0,) * 4
        self.version = 281
        self.cur = 0
        self.nodes = []        # (minx,miny,minz,maxx,maxy,maxz, escapeOrTri)
        self.node_cap = 0
        self.trav = 0
        self.subtrees = []     # (min3, max3, root, size, pad3)
        self.sub_cap = 0
        self.mesh_min = self.mesh_max = (0.0,) * 4

    @property
    def ntri(self):
        return len(self.tri_bytes)


def read_collision(d):
    m = CollisionMesh()
    o = 0
    def need(count, size):
        if count < 0 or count * size > len(d) - o:
            raise ValueError("corrupt or wrong file type (count runs past the end of the file)")
    nv = struct.unpack_from('<I', d, o)[0]; o += 4; need(nv, 16)
    m.verts = [struct.unpack_from('<4f', d, o + 16 * i) for i in range(nv)]; o += 16 * nv
    ni = struct.unpack_from('<I', d, o)[0]; o += 4; need(ni, 2)
    m.indices = list(struct.unpack_from('<%dH' % ni, d, o)); o += 2 * ni
    nt = struct.unpack_from('<I', d, o)[0]; o += 4; need(nt, 1)
    m.tri_bytes = list(d[o:o + nt]); o += nt
    nm = struct.unpack_from('<I', d, o)[0]; o += 4; need(nm, 44)
    for _ in range(nm):
        name = d[o:o + 32].split(b'\0')[0].decode('latin1')
        cosv, a, cnt, c, dd = struct.unpack_from('<f4H', d, o + 32)
        m.mats.append([name, cosv, a, cnt, c, dd]); o += 44
    m.bvh_min = struct.unpack_from('<4f', d, o); m.bvh_max = struct.unpack_from('<4f', d, o + 16)
    m.quant = struct.unpack_from('<4f', d, o + 32)
    m.version, m.cur = struct.unpack_from('<2i', d, o + 48)
    if d[o + 56] != 1 or d[o + 57:o + 81] != bytes(24):
        raise ValueError("unsupported BVH variant")
    m.node_cap, size = struct.unpack_from('<2i', d, o + 81); o += 89; need(size, 16)
    m.nodes = [struct.unpack_from('<6HI', d, o + 16 * i) for i in range(size)]; o += 16 * size
    m.trav = struct.unpack_from('<i', d, o)[0]; o += 4
    m.sub_cap, k = struct.unpack_from('<2i', d, o); o += 8; need(k, 32)
    for i in range(k):
        v = struct.unpack_from('<6H2I3I', d, o + 32 * i)
        m.subtrees.append((v[0:3], v[3:6], v[6], v[7], v[8:11]))
    o += 32 * k
    kc = struct.unpack_from('<i', d, o)[0]; o += 4
    if kc != k:
        raise ValueError("subtree count mismatch")
    m.mesh_min = struct.unpack_from('<4f', d, o); m.mesh_max = struct.unpack_from('<4f', d, o + 16); o += 32
    if o != len(d):
        raise ValueError("%d unread bytes" % (len(d) - o))
    return m


def write_collision(m):
    out = bytearray()
    out += struct.pack('<I', len(m.verts))
    for v in m.verts: out += struct.pack('<4f', *v)
    out += struct.pack('<I', len(m.indices)) + struct.pack('<%dH' % len(m.indices), *m.indices)
    out += struct.pack('<I', len(m.tri_bytes)) + bytes(m.tri_bytes)
    out += struct.pack('<I', len(m.mats))
    for name, cosv, a, cnt, c, dd in m.mats:
        nm = name.encode('latin1')[:31]
        out += nm + b'\0' * (32 - len(nm)) + struct.pack('<f4H', cosv, a, cnt, c, dd)
    out += struct.pack('<4f4f4f', *m.bvh_min, *m.bvh_max, *m.quant)
    out += struct.pack('<2i', m.version, m.cur) + b'\x01' + bytes(24)
    out += struct.pack('<2i', m.node_cap, len(m.nodes))
    for n in m.nodes: out += struct.pack('<6HI', *n)
    out += struct.pack('<i', m.trav)
    out += struct.pack('<2i', m.sub_cap, len(m.subtrees))
    for mn, mx, root, size, pad in m.subtrees:
        out += struct.pack('<6H2I3I', *mn, *mx, root, size, *pad)
    out += struct.pack('<i', len(m.subtrees))
    out += struct.pack('<4f4f', *m.mesh_min, *m.mesh_max)
    return bytes(out)


# ================================================================ BVH generation (Bullet 2.81 btQuantizedBvh)
import numpy as _np

_F = _np.float32
MAX_SUBTREE_SIZE_IN_BYTES = 2048


def _build_bvh(verts, indices):
    """Reproduce btOptimizedBvh::build (quantized) in float32.
    Returns dict(bvh_min, bvh_max, quant, cur, nodes, node_cap, subtrees, sub_cap, mesh_min, mesh_max)."""
    n = len(indices) // 3
    if n == 0:
        raise ValueError("collision mesh has no triangles")
    P = [tuple(_F(c) for c in v[:3]) for v in verts]
    mn = [min(p[k] for p in P) for k in range(3)]
    mx = [max(p[k] for p in P) for k in range(3)]
    one = _F(1.0)
    bmin = [mn[k] - one for k in range(3)]
    bmax = [mx[k] + one for k in range(3)]
    size = [bmax[k] - bmin[k] for k in range(3)]
    quant = [_F(65533.0) / size[k] for k in range(3)]

    def quantize(pt, is_max):
        out = []
        for k in range(3):
            v = (pt[k] - bmin[k]) * quant[k]
            if is_max:
                out.append((int(v + one) | 1) & 0xFFFF)
            else:
                out.append(int(v) & 0xFFFE)
        return out

    def unq(q):
        return [_F(q[k]) / quant[k] + bmin[k] for k in range(3)]

    # leaf nodes: [qmin(3), qmax(3), triIndex, center(3)]
    half = _F(0.5)
    leaves = []
    for t in range(n):
        tri = [P[indices[3 * t + j]] for j in range(3)]
        lo = [min(tri[0][k], tri[1][k], tri[2][k]) for k in range(3)]
        hi = [max(tri[0][k], tri[1][k], tri[2][k]) for k in range(3)]
        for k in range(3):                       # Bullet: pad (near-)flat triangle AABBs
            if hi[k] - lo[k] < _F(0.002):
                hi[k] = hi[k] + _F(0.001)
                lo[k] = lo[k] - _F(0.001)
        qmin = quantize(lo, 0); qmax = quantize(hi, 1)
        umin = unq(qmin); umax = unq(qmax)
        center = [half * (umax[k] + umin[k]) for k in range(3)]
        leaves.append([qmin, qmax, t, center, umin, umax])

    nodes = [None] * (2 * n)          # each: [qmin[3], qmax[3], escapeOrTri]
    subtrees = []
    cur = [0]

    def calc_axis(s, e):
        cnt = e - s
        means = [_F(0)] * 3
        for i in range(s, e):
            c = leaves[i][3]
            for k in range(3):
                means[k] = means[k] + c[k]
        inv = _F(1.0) / _F(cnt)
        means = [means[k] * inv for k in range(3)]
        var = [_F(0)] * 3
        for i in range(s, e):
            c = leaves[i][3]
            for k in range(3):
                d = c[k] - means[k]
                var[k] = var[k] + d * d
        f = _F(1.0) / (_F(cnt) - _F(1.0))
        var = [var[k] * f for k in range(3)]
        if var[0] < var[1]:
            return 2 if var[1] < var[2] else 1
        return 2 if var[0] < var[2] else 0

    def split_index(s, e, axis):
        cnt = e - s
        means = [_F(0)] * 3
        for i in range(s, e):
            c = leaves[i][3]
            for k in range(3):
                means[k] = means[k] + c[k]
        inv = _F(1.0) / _F(cnt)
        means = [means[k] * inv for k in range(3)]
        sv = means[axis]
        si = s
        for i in range(s, e):
            if leaves[i][3][axis] > sv:
                leaves[i], leaves[si] = leaves[si], leaves[i]
                si += 1
        rb = cnt // 3
        if si <= s + rb or si >= e - 1 - rb:
            si = s + (cnt >> 1)
        return si

    def update_headers(li, ri):
        for ci in (li, ri):
            nd = nodes[ci]
            sz = 1 if nd[6] >= 0 else -nd[6]
            if sz * 16 <= MAX_SUBTREE_SIZE_IN_BYTES:
                subtrees.append((tuple(nd[0:3]), tuple(nd[3:6]), ci, sz, (0, 0, 0)))

    import sys
    sys.setrecursionlimit(max(10000, sys.getrecursionlimit()))

    def build(s, e):
        cnt = e - s
        ci = cur[0]
        if cnt == 1:
            lf = leaves[s]
            nodes[cur[0]] = [list(lf[0]), list(lf[1]), lf[2]] if False else [lf[0][0], lf[0][1], lf[0][2], lf[1][0], lf[1][1], lf[1][2], lf[2]]
            cur[0] += 1
            return
        axis = calc_axis(s, e)
        si = split_index(s, e, axis)
        idx = cur[0]
        qmin = quantize(bmax, 0); qmax = quantize(bmin, 1)
        for i in range(s, e):
            a = quantize(leaves[i][4], 0); b = quantize(leaves[i][5], 1)
            for k in range(3):
                if qmin[k] > a[k]: qmin[k] = a[k]
                if qmax[k] < b[k]: qmax[k] = b[k]
        nodes[idx] = [qmin[0], qmin[1], qmin[2], qmax[0], qmax[1], qmax[2], 0]
        cur[0] += 1
        left = cur[0]
        build(s, si)
        right = cur[0]
        build(si, e)
        esc = cur[0] - ci
        if esc * 16 > MAX_SUBTREE_SIZE_IN_BYTES:
            update_headers(left, right)
        nodes[idx][6] = -esc

    build(0, n)
    if not subtrees:
        nd = nodes[0]
        sz = 1 if nd[6] >= 0 else -nd[6]
        subtrees.append((tuple(nd[0:3]), tuple(nd[3:6]), 0, sz, (0, 0, 0)))
    # normalise subtree entries to (min3,max3,root,size,pad)
    norm = []
    for st in subtrees:
        mn3, mx3, root, sz, pad = st
        if len(mn3) == 7:
            pass
        norm.append((tuple(mn3), tuple(mx3), root, sz, pad))
    for i in range(len(nodes)):
        if nodes[i] is None:
            nodes[i] = [0, 0, 0, 0, 0, 0, 0]
    sub_cap = 1
    while sub_cap < len(norm):
        sub_cap *= 2
    return dict(bvh_min=tuple(float(x) for x in bmin) + (0.0,), bvh_max=tuple(float(x) for x in bmax) + (0.0,),
                quant=tuple(float(x) for x in quant) + (0.0,), cur=cur[0],
                nodes=[tuple(nd[:7]) for nd in nodes], node_cap=2 * n,
                subtrees=norm, sub_cap=sub_cap,
                mesh_min=tuple(float(x) for x in mn) + (0.0,), mesh_max=tuple(float(x) for x in mx) + (0.0,))


# ================================================================ derived per-triangle edge flags
import math as _math
import collections as _collections

COS_30 = 0.8660254


def compute_edge_flags(verts, indices, any_neighbor=True):
    """Bits 0..2 (edge v0v1, v1v2, v2v0) set when the edge is shared with a neighbouring triangle,
    is convex and the dihedral angle is >= 30 degrees. Returns list of 0..7 per triangle."""
    P = verts
    T = [tuple(indices[i:i + 3]) for i in range(0, len(indices), 3)]

    def kp(i):
        p = P[i]
        return (round(p[0], 4), round(p[1], 4), round(p[2], 4))

    def sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
    def cross(a, b): return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
    def dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

    def unit(v):
        l = _math.sqrt(dot(v, v))
        return (v[0] / l, v[1] / l, v[2] / l) if l > 1e-20 else (0.0, 0.0, 0.0)

    edges = _collections.defaultdict(list)
    for t, tri in enumerate(T):
        for e in range(3):
            edges[frozenset((kp(tri[e]), kp(tri[(e + 1) % 3])))].append((t, e))
    N = [unit(cross(sub(P[t[1]], P[t[0]]), sub(P[t[2]], P[t[0]]))) for t in T]
    out = []
    for t, tri in enumerate(T):
        bits = 0
        for e in range(3):
            a = tri[e]
            nb = [x for x in edges[frozenset((kp(tri[e]), kp(tri[(e + 1) % 3])))] if x[0] != t]
            if not nb or (len(nb) > 1 and not any_neighbor):
                continue
            hit = False
            for u, ue in nb:
                o2 = T[u][(ue + 2) % 3]
                if dot(N[t], N[u]) < COS_30 and dot(N[t], sub(P[o2], P[a])) < -1e-6:
                    hit = True
                    break
            if hit:
                bits |= 1 << e
        out.append(bits)
    return out


# ================================================================ high level: triangles <-> collision file
# collision-material asset name -> (type name stored in the mesh, flag nibble stored as c >> 8)
# (flag nibble = 1 | f1<<1 | f2<<2 | f3<<3 from VuCollisionMaterialAsset)
MATERIAL_ASSETS = {
    'Concrete': ('Concrete', 7), 'Dirt': ('Dirt', 7), 'Glass': ('Glass', 1), 'Grass': ('Grass', 7),
    'Ice': ('Ice', 7), 'Ice_NoDarken': ('Ice', 9), 'Ice_NoShadow': ('Ice', 1), 'Metal': ('Metal', 7),
    'Mud': ('Mud', 7), 'None': ('<none>', 1), 'Plastic': ('Plastic', 7), 'Ramp': ('Ramp', 7),
    'Rock': ('Rock', 7), 'Rock_NoDarken': ('Rock', 9), 'Sand': ('Sand', 7), 'Snow': ('Snow', 7),
    'Water': ('Water', 5), 'Wood': ('Wood', 7),
}
_INVERSE = {v: k for k, v in MATERIAL_ASSETS.items()}
COS_SLOPE = struct.unpack('<f', struct.pack('<f', _math.cos(_math.radians(30.0))))[0]


def asset_name(type_name, flags):
    """Blender-facing name for a (type, flags) pair; unknown combos become 'Type@flags'."""
    n = _INVERSE.get((type_name, flags))
    return n if n else "%s@%d" % (type_name, flags)


def type_and_flags(name):
    if name in MATERIAL_ASSETS:
        return MATERIAL_ASSETS[name]
    if '@' in name:
        t, f = name.rsplit('@', 1)
        if f.isdigit():
            return t, int(f)
    return name, 7                           # unknown name: treat as a plain solid material


def collision_to_triangles(m):
    """-> verts[(x,y,z)], tris[(a,b,c)], tri_assets[str], tri_flags[int 0..7], tri_slots[int], mat table [asset names]
    (the table may contain the same name more than once - the engine's own files do)"""
    verts = [v[:3] for v in m.verts]
    tris = [tuple(m.indices[i:i + 3]) for i in range(0, len(m.indices), 3)]
    names = [asset_name(mt[0], mt[4] >> 8) for mt in m.mats]
    slots = [b & 31 for b in m.tri_bytes]
    assets = [names[s] for s in slots]
    flags = [b >> 5 for b in m.tri_bytes]
    return verts, tris, assets, flags, slots, names


def build_collision(verts, tris, tri_assets, tri_flags=None, mat_table=None, tri_slots=None):
    """Build a complete, engine-ready collision mesh from plain triangles.
    verts: [(x,y,z)] (all must be referenced) ; tris: [(a,b,c)] ; tri_assets: material (asset) name per triangle
    tri_flags: edge flags 0..7 per triangle, or None to generate them
    mat_table/tri_slots: original material table + per-triangle slot, used to keep duplicate entries intact"""
    if not tris:
        raise ValueError("collision mesh has no triangles")
    if len(verts) > 65536:
        raise ValueError("collision mesh has %d vertices (max 65536)" % len(verts))
    table = list(mat_table or [])
    ids = []
    for t, a in enumerate(tri_assets):
        sl = tri_slots[t] if tri_slots is not None else None
        if sl is not None and 0 <= sl < len(table) and table[sl] == a:
            ids.append(sl)
        elif a in table:
            ids.append(table.index(a))
        else:
            table.append(a); ids.append(len(table) - 1)
    used = sorted(set(ids))
    if len(used) > 32:
        raise ValueError("more than 32 collision materials")
    remap = {u: i for i, u in enumerate(used)}
    perm = sorted(range(len(tris)), key=lambda t: remap[ids[t]])      # stable: sorted by material
    sverts = [(float(v[0]), float(v[1]), float(v[2]), 1.0) for v in verts]
    sidx = []
    for t in perm:
        sidx.extend(tris[t])
    if tri_flags is None or any(f is None for f in tri_flags):
        gen = compute_edge_flags(sverts, sidx)           # generated for triangles without stored flags
        fl_sorted = [gen[k] if (tri_flags is None or tri_flags[t] is None) else tri_flags[t] for k, t in enumerate(perm)]
    else:
        fl_sorted = [tri_flags[t] for t in perm]
    m = CollisionMesh()
    m.verts = sverts
    m.indices = sidx
    m.tri_bytes = [remap[ids[t]] | (fl_sorted[k] << 5) for k, t in enumerate(perm)]
    start = 0
    for u in used:
        cnt = sum(1 for t in perm if ids[t] == u)
        typ, fl = type_and_flags(table[u])
        m.mats.append([typ, COS_SLOPE, 3 * start, cnt, fl << 8, 0])
        start += cnt
    b = _build_bvh(sverts, sidx)
    m.bvh_min, m.bvh_max, m.quant = b['bvh_min'], b['bvh_max'], b['quant']
    m.version, m.cur = 281, b['cur']
    m.nodes = [tuple(n[:6]) + (n[6] & 0xFFFFFFFF,) for n in b['nodes']]
    m.node_cap = b['node_cap']
    m.trav = 0
    m.subtrees = b['subtrees']; m.sub_cap = b['sub_cap']
    m.mesh_min, m.mesh_max = b['mesh_min'], b['mesh_max']
    return m


def geometry_hash(verts, tris):
    """Stable fingerprint of vertex positions + triangle indices (tolerates float noise)."""
    import hashlib
    h = hashlib.md5()
    for v in verts:
        h.update(struct.pack('<3i', *[int(round(c * 100000.0)) for c in v[:3]]))
    for t in tris:
        h.update(struct.pack('<3I', *t))
    return h.hexdigest()


def validate_collision(m):
    """Raise ValueError if the collision mesh could not be loaded safely by the engine."""
    n = len(m.tri_bytes)
    if n == 0:
        raise ValueError("collision mesh has no triangles")
    if len(m.verts) > 65536:
        raise ValueError("collision mesh has %d vertices (max 65536)" % len(m.verts))
    if len(m.indices) != 3 * n:
        raise ValueError("index count does not match triangle count")
    if m.indices and max(m.indices) >= len(m.verts):
        raise ValueError("an index points past the vertex array")
    for v in m.verts:
        if not all(_math.isfinite(c) for c in v):
            raise ValueError("collision mesh has a non-finite vertex position")
    if not 1 <= len(m.mats) <= 32:
        raise ValueError("collision mesh needs 1 to 32 materials")
    if sum(x[3] for x in m.mats) != n:
        raise ValueError("material triangle counts do not add up")
    if any((b & 31) >= len(m.mats) for b in m.tri_bytes):
        raise ValueError("a triangle references a missing material")
    if len(m.nodes) != 2 * n or m.cur != 2 * n - 1:
        raise ValueError("BVH node count is inconsistent")
    if not m.subtrees:
        raise ValueError("BVH has no subtree headers")
    chk = read_collision(write_collision(m))                 # must re-parse cleanly
    if chk.nodes != [tuple(x) for x in m.nodes]:
        raise ValueError("collision data does not survive a write/read cycle")
