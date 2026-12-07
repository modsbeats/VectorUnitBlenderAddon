"""
Vector Unit (Beach Buggy Racing engine) model container reader / writer.
Pure Python (no bpy) so it can be tested outside Blender.

File layout (little endian) - reverse engineered, validated on 961 files:

  u32 nMaterials ; cstr[nMaterials]                    material asset names
  u32 nMeshes
  nMeshes x {
      cstr name                                         Maya DAG path, e.g. "|models|A|AShape"
      u32 nChunks
      nChunks x { u32 group, u32 material, u32 vertMin, u32 vertMax,
                  u32 indexStart, u32 triCount, f32[8] bbox(min xyz0,max xyz0) }
      f32[8] meshBBox
  }
  u32 nGroups
  nGroups x { u32 stride, u32 vbBytes, VB, u32 nIndices, u16 IB[] }
  --- tail, one of ---
  static   : u32 nRoots ; node tree (depth-first)
               node = cstr name, f32[16] matrix, u8 hasMesh, [u32 meshIndex if hasMesh], u32 nChildren
  animated : u32 nBones ; char[32] name[n] ; i32 parent[n] ;
             n x {f32 pos[3], i16 quat[4] (X,Y,Z,W /32767; row-vector/transposed convention), f32 scale[3]} ; f32[8] bbox
"""
import struct

# ----------------------------------------------------------------- vertex layouts
# field codes: P pos(3f) N normal(4 s8) T tangent(4 s8) U uv(2f) C color(4 u8)
#              W weights(4 u8) I bone indices(4 u8)
LAYOUTS = {
    'PU':    'PU',        # 20
    'PNU':   'PNU',       # 24
    'PNUC':  'PNUC',      # 28
    'PNTU':  'PNTU',      # 28
    'PNTUC': 'PNTUC',     # 32
    'PNUWI': 'PNUWI',     # 32 skinned
    'PNTUWI':'PNTUWI',    # 36 skinned
    'PNUWIC':'PNUWIC',    # 36 skinned
}
FIELD_SIZE = {'P': 12, 'N': 4, 'T': 4, 'U': 8, 'C': 4, 'W': 4, 'I': 4}

def layout_stride(l):
    return sum(FIELD_SIZE[c] for c in l)

def _sb(x):
    return x - 256 if x > 127 else x

def _vertex_ok(layout, buf, b, nbones):
    """Plausibility of ONE vertex decoded with `layout` (position, unit normal, sane UV, valid skin)."""
    o = 0
    nrm = None
    wts = None
    for c in layout:
        if c == 'P':
            p = struct.unpack_from('<3f', buf, b + o)
            if not all(x == x and abs(x) < 1e7 for x in p):
                return False
        elif c in 'NT':
            v = [_sb(buf[b + o + k]) / 127.0 for k in range(3)]
            ln = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) ** 0.5
            if c == 'N':
                if not (ln == 0 or 0.8 < ln < 1.2):
                    return False
                nrm = v
            else:                                   # zero tangents are allowed (files written by older tools)
                if ln != 0:
                    if not 0.9 < ln < 1.1:
                        return False
                    if nrm is not None and abs(sum(nrm[k] * v[k] for k in range(3))) > 0.15:
                        return False
        elif c == 'U':
            for x in struct.unpack_from('<2f', buf, b + o):
                if not (x == x and abs(x) <= 64.0 and (x == 0 or abs(x) > 1e-20)):
                    return False
        elif c == 'W':
            wts = buf[b + o:b + o + 4]
            if not 1 <= sum(wts) <= 255:
                return False
        elif c == 'I':
            if wts is not None and any(w and buf[b + o + k] >= nbones for k, w in enumerate(wts)):
                return False
        o += FIELD_SIZE[c]
    return True


def _layout_score(layout, buf, off, stride, count, nbones):
    n = min(count, 256)
    if n == 0:
        return 0.0
    step = max(1, count // n)
    idx = range(0, count, step)
    good = sum(1 for i in idx if _vertex_ok(layout, buf, off + i * stride, nbones))
    return good / float(len(idx))


_CANDIDATES = {28: ['PNTU', 'PNUC'], 36: ['PNTUWI', 'PNUWIC']}


def detect_layout(buf, off, stride, count, skinned, nbones=0):
    if stride == 20:
        return 'PU'
    if stride == 24:
        return 'PNU'
    if stride == 32:
        return 'PNUWI' if skinned else 'PNTUC'
    if stride in _CANDIDATES:
        cands = _CANDIDATES[stride]
        best, best_s = cands[0], _layout_score(cands[0], buf, off, stride, count, nbones)
        for c in cands[1:]:                         # an alternative must be strictly more plausible to win
            s = _layout_score(c, buf, off, stride, count, nbones)
            if s > best_s + 1e-9:
                best, best_s = c, s
        return best
    raise ValueError("unsupported vertex stride %d" % stride)

# ----------------------------------------------------------------- data classes
class Chunk:
    __slots__ = ('group', 'material', 'vmin', 'vmax', 'istart', 'ntri', 'bbox')
    def __init__(s, group=0, material=0, vmin=0, vmax=0, istart=0, ntri=0, bbox=None):
        s.group, s.material, s.vmin, s.vmax, s.istart, s.ntri = group, material, vmin, vmax, istart, ntri
        s.bbox = bbox or (0.0,) * 8

class Mesh:
    def __init__(s, name=''):
        s.name = name; s.chunks = []; s.bbox = (0.0,) * 8

class Group:
    """Vertex data kept as parallel lists. Normals/tangents keep the raw 4 signed bytes."""
    def __init__(s, layout):
        s.layout = layout
        s.pos = []; s.nor = []; s.tan = []; s.uv = []; s.col = []; s.wgt = []; s.idx = []
        s.indices = []
    @property
    def nverts(s):
        return len(s.pos)

class Node:
    __slots__ = ('name', 'matrix', 'mesh', 'parent')
    def __init__(s, name, matrix, mesh=-1, parent=-1):
        s.name, s.matrix, s.mesh, s.parent = name, tuple(matrix), mesh, parent

class Bone:
    __slots__ = ('name', 'parent', 'pos', 'quat', 'scale')
    def __init__(s, name, parent, pos, quat, scale):
        s.name, s.parent, s.pos, s.quat, s.scale = name, parent, tuple(pos), tuple(quat), tuple(scale)
        # quat = raw int16 (W,X,Y,Z)

class Model:
    def __init__(s):
        s.materials = []; s.meshes = []; s.groups = []
        s.nodes = []          # static
        s.bones = None        # animated: list[Bone]
        s.skel_bbox = None
    @property
    def animated(s):
        return s.bones is not None

# ----------------------------------------------------------------- reader
class _R:
    def __init__(s, d): s.d = d; s.o = 0
    def u32(s):
        v = struct.unpack_from('<I', s.d, s.o)[0]; s.o += 4; return v
    def cstr(s):
        e = s.d.index(b'\0', s.o); v = s.d[s.o:e].decode('latin1'); s.o = e + 1; return v
    def f(s, n):
        v = struct.unpack_from('<%df' % n, s.d, s.o); s.o += 4 * n; return v

def _read_nodes(d, r):
    nodes = []
    def node(parent):
        name = r.cstr(); mat = r.f(16)
        has = d[r.o]; r.o += 1
        mi = r.u32() if has else -1
        nch = r.u32()
        idx = len(nodes); nodes.append(Node(name, mat, mi, parent))
        for _ in range(nch):
            node(idx)
    for _ in range(r.u32()):
        node(-1)
    return nodes

def _read_skeleton(d, r):
    nb = r.u32()
    if nb * 68 + 32 > len(d) - r.o:
        raise ValueError("corrupt skeleton header")
    names = []
    for _ in range(nb):
        names.append(d[r.o:r.o + 32].split(b'\0')[0].decode('latin1')); r.o += 32
    parents = struct.unpack_from('<%di' % nb, d, r.o); r.o += 4 * nb
    bones = []
    for i in range(nb):
        pos = struct.unpack_from('<3f', d, r.o)
        q = struct.unpack_from('<4h', d, r.o + 12)
        sc = struct.unpack_from('<3f', d, r.o + 20)
        r.o += 32
        bones.append(Bone(names[i], parents[i], pos, q, sc))
    return bones, r.f(8)

def read_model(d):
    r = _R(d); m = Model()
    m.materials = [r.cstr() for _ in range(r.u32())]
    for _ in range(r.u32()):
        me = Mesh(r.cstr())
        for _ in range(r.u32()):
            g, mat, vmin, vmax, ist, nt = struct.unpack_from('<6I', d, r.o); r.o += 24
            me.chunks.append(Chunk(g, mat, vmin, vmax, ist, nt, r.f(8)))
        me.bbox = r.f(8)
        m.meshes.append(me)
    raw_groups = []
    for _ in range(r.u32()):
        stride = r.u32(); size = r.u32()
        if stride == 0 or size % stride or size > len(d) - r.o:
            raise ValueError("corrupt vertex buffer header")
        vo = r.o; r.o += size
        ni = r.u32(); io = r.o
        if 2 * ni > len(d) - r.o:
            raise ValueError("corrupt index buffer header")
        r.o += 2 * ni
        raw_groups.append((stride, size // stride, vo, ni, io))
    tail = r.o
    # decide static/animated by which tail parses to exact EOF
    try:
        rr = _R(d); rr.o = tail
        m.nodes = _read_nodes(d, rr)
        if rr.o != len(d): raise ValueError
        skinned = False
    except Exception:
        rr = _R(d); rr.o = tail
        m.bones, m.skel_bbox = _read_skeleton(d, rr)
        if rr.o != len(d):
            raise ValueError("unrecognised tail (%d bytes unread)" % (len(d) - rr.o))
        m.nodes = []
        skinned = True
    for stride, nv, vo, ni, io in raw_groups:
        lay = detect_layout(d, vo, stride, nv, skinned, len(m.bones) if m.bones else 0)
        g = Group(lay)
        for i in range(nv):
            b = vo + i * stride
            for c in lay:
                if c == 'P': g.pos.append(struct.unpack_from('<3f', d, b))
                elif c == 'N': g.nor.append(struct.unpack_from('<4b', d, b))
                elif c == 'T': g.tan.append(struct.unpack_from('<4b', d, b))
                elif c == 'U': g.uv.append(struct.unpack_from('<2f', d, b))
                elif c == 'C': g.col.append(struct.unpack_from('<4B', d, b))
                elif c == 'W': g.wgt.append(struct.unpack_from('<4B', d, b))
                elif c == 'I': g.idx.append(struct.unpack_from('<4B', d, b))
                b += FIELD_SIZE[c]
        g.indices = list(struct.unpack_from('<%dH' % ni, d, io))
        m.groups.append(g)
    return m

# ----------------------------------------------------------------- writer
def _cstr(s): return s.encode('latin1') + b'\0'

def _write_nodes(m):
    kids = {}
    roots = []
    for i, n in enumerate(m.nodes):
        (roots if n.parent < 0 else kids.setdefault(n.parent, [])).append(i)
    out = bytearray(struct.pack('<I', len(roots)))
    def emit(i):
        n = m.nodes[i]
        out.extend(_cstr(n.name)); out.extend(struct.pack('<16f', *n.matrix))
        if n.mesh >= 0:
            out.extend(b'\x01'); out.extend(struct.pack('<I', n.mesh))
        else:
            out.extend(b'\x00')
        ch = kids.get(i, [])
        out.extend(struct.pack('<I', len(ch)))
        for c in ch: emit(c)
    for r_ in roots: emit(r_)
    return bytes(out)

def _write_skeleton(m):
    n = len(m.bones)
    out = bytearray(struct.pack('<I', n))
    for b in m.bones:
        nm = b.name.encode('latin1')[:31]; out.extend(nm + b'\0' * (32 - len(nm)))
    out.extend(struct.pack('<%di' % n, *[b.parent for b in m.bones]))
    for b in m.bones:
        out.extend(struct.pack('<3f4h3f', *b.pos, *b.quat, *b.scale))
    out.extend(struct.pack('<8f', *m.skel_bbox))
    return bytes(out)

def write_model(m):
    out = bytearray()
    out.extend(struct.pack('<I', len(m.materials)))
    for s in m.materials: out.extend(_cstr(s))
    out.extend(struct.pack('<I', len(m.meshes)))
    for me in m.meshes:
        out.extend(_cstr(me.name)); out.extend(struct.pack('<I', len(me.chunks)))
        for c in me.chunks:
            out.extend(struct.pack('<6I8f', c.group, c.material, c.vmin, c.vmax, c.istart, c.ntri, *c.bbox))
        out.extend(struct.pack('<8f', *me.bbox))
    out.extend(struct.pack('<I', len(m.groups)))
    for g in m.groups:
        stride = layout_stride(g.layout)
        out.extend(struct.pack('<II', stride, stride * g.nverts))
        for i in range(g.nverts):
            for c in g.layout:
                if c == 'P': out.extend(struct.pack('<3f', *g.pos[i]))
                elif c == 'N': out.extend(struct.pack('<4b', *g.nor[i]))
                elif c == 'T': out.extend(struct.pack('<4b', *g.tan[i]))
                elif c == 'U': out.extend(struct.pack('<2f', *g.uv[i]))
                elif c == 'C': out.extend(struct.pack('<4B', *g.col[i]))
                elif c == 'W': out.extend(struct.pack('<4B', *g.wgt[i]))
                elif c == 'I': out.extend(struct.pack('<4B', *g.idx[i]))
        out.extend(struct.pack('<I', len(g.indices)))
        out.extend(struct.pack('<%dH' % len(g.indices), *g.indices))
    out.extend(_write_skeleton(m) if m.animated else _write_nodes(m))
    return bytes(out)


# ----------------------------------------------------------------- safety validation
def validate_model(m):
    """Raise ValueError if the model could not be loaded safely by the engine.
    Run before writing so a bad export never reaches the game."""
    import math
    nmat, ng = len(m.materials), len(m.groups)
    if not m.meshes:
        raise ValueError("model has no meshes")
    for gi, g in enumerate(m.groups):
        if g.nverts > 65536:
            raise ValueError("group %d has %d vertices (max 65536, 16-bit indices)" % (gi, g.nverts))
        if len(g.indices) % 3:
            raise ValueError("group %d index count is not a multiple of 3" % gi)
        if g.indices and max(g.indices) >= g.nverts:
            raise ValueError("group %d has an index past its vertex buffer" % gi)
        for p in g.pos:
            if not all(math.isfinite(c) for c in p):
                raise ValueError("group %d has a non-finite vertex position" % gi)
        if 'U' in g.layout:
            for u in g.uv:
                if not all(math.isfinite(c) for c in u):
                    raise ValueError("group %d has a non-finite UV" % gi)
        if 'W' in g.layout:
            nb = len(m.bones) if m.bones is not None else 0
            for w, i in zip(g.wgt, g.idx):
                if not 1 <= sum(w) <= 255:      # the game's own files include sums below 255
                    raise ValueError("group %d: skin weights must sum to 1..255" % gi)
                for k in range(4):
                    if w[k] and i[k] >= nb:
                        raise ValueError("group %d references bone %d but the skeleton has %d" % (gi, i[k], nb))
    for me in m.meshes:
        for c in me.chunks:
            if c.group >= ng:
                raise ValueError("mesh %r: chunk uses missing group %d" % (me.name, c.group))
            if c.material >= nmat:
                raise ValueError("mesh %r: chunk uses missing material %d" % (me.name, c.material))
            g = m.groups[c.group]
            if c.istart + 3 * c.ntri > len(g.indices):
                raise ValueError("mesh %r: chunk index range runs past the index buffer" % me.name)
            if c.ntri and (c.vmax >= g.nverts or c.vmin > c.vmax):
                raise ValueError("mesh %r: chunk vertex range is invalid" % me.name)
    if m.bones is not None:
        names = set()
        for i, b in enumerate(m.bones):
            if b.parent >= i or b.parent < -1:
                raise ValueError("bone %r: parent must come before the bone" % b.name)
            if len(b.name.encode('latin1', 'replace')) > 31:
                raise ValueError("bone name %r is longer than 31 characters" % b.name)
            if b.name in names:
                raise ValueError("duplicate bone name %r" % b.name)
            names.add(b.name)
            if not all(math.isfinite(c) for c in b.pos + b.scale):
                raise ValueError("bone %r has non-finite values" % b.name)
    else:
        for i, n in enumerate(m.nodes):
            if n.parent >= i:
                raise ValueError("node %r: parent must come before the node" % n.name)
            if n.mesh >= len(m.meshes):
                raise ValueError("node %r references a missing mesh" % n.name)
        if sorted(n.mesh for n in m.nodes if n.mesh >= 0) != list(range(len(m.meshes))):
            raise ValueError("every mesh must be referenced by exactly one node")
