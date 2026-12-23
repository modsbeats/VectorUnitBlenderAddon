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
# field codes
#   P pos f32x3        U uv f32x2        C colour u8x4        W weights u8x4        I bone indices u8x4
#   mobile : N normal s8x4   T tangent s8x4
#   PC     : n normal s16x4 (snorm)   t tangent s16x4        h normal f16x4   j tangent f16x4
#            F normal f32x3           G tangent f32x3        X 8 opaque bytes (kept verbatim)
#   PS4    : u uv f16x2 (instead of U f32x2) - everything else as mobile; 32-byte skinned vertex
# PC builds use a wider vertex (e.g. 44 bytes instead of 36 for skinned+tangent: the PMR shows a 32-byte gap instead
# of 24). Which wide encoding a file uses is detected from the data itself (see detect_layout).
CODEC = {
    'P': ('<3f', 12), 'U': ('<2f', 8), 'C': ('<4B', 4), 'W': ('<4B', 4), 'I': ('<4B', 4),
    'N': ('<4b', 4), 'T': ('<4b', 4),
    'n': ('<4h', 8), 't': ('<4h', 8), 'h': ('<4H', 8), 'j': ('<4H', 8),
    'F': ('<3f', 12), 'G': ('<3f', 12), 'X': ('<8s', 8),
    'u': ('<2e', 4),                       # half-float UV (PS4)
}
FIELD_SIZE = {k: v[1] for k, v in CODEC.items()}
NORMAL_CODES = 'NnhF'
TANGENT_CODES = 'TtjG'
WIDE_CODES = 'nthjFGX'
UV_CODES = 'Uu'


def uv_code(layout):
    return next((c for c in layout if c in UV_CODES), None)



def normal_code(layout):
    return next((c for c in layout if c in NORMAL_CODES), None)


def tangent_code(layout):
    return next((c for c in layout if c in TANGENT_CODES), None)


def is_pc_layout(layout):
    return any(c in WIDE_CODES for c in layout)


def decode_vec(code, raw):
    """raw field -> (x,y,z) floats (not normalised)."""
    if code in 'NT':
        return tuple(c / 127.0 for c in raw[:3])
    if code in 'nt':
        return tuple(c / 32767.0 for c in raw[:3])
    if code in 'hj':
        return struct.unpack('<3e', struct.pack('<3H', *raw[:3]))
    return tuple(float(c) for c in raw[:3])


def encode_vec(code, v):
    """(x,y,z) floats -> raw field in the group's native form."""
    if code in 'NT':
        return tuple(max(-127, min(127, int(round(c * 127.0)))) for c in v[:3]) + (0,)
    if code in 'nt':
        return tuple(max(-32767, min(32767, int(round(c * 32767.0)))) for c in v[:3]) + (0,)
    if code in 'hj':
        return struct.unpack('<3H', struct.pack('<3e', *[max(-65000.0, min(65000.0, float(c))) for c in v[:3]])) + (0,)
    return tuple(float(c) for c in v[:3])


def layout_stride(l):
    return sum(FIELD_SIZE[c] for c in l)

def _sb(x):
    return x - 256 if x > 127 else x

def _vertex_ok(layout, buf, b, nbones, strict=False):
    """Plausibility of ONE vertex decoded with `layout` (position, unit normal, sane UV, valid skin).
    Returns False, or True / 0.5: with strict=True a zero normal is only 'half plausible' (an axis-aligned float
    normal such as (0,0,1) looks like zero bytes to the 8-bit layouts, so zeros must not win a tie)."""
    o = 0
    nrm = None
    wts = None
    soft = False
    for c in layout:
        fmt, size = CODEC[c]
        if c == 'P':
            p = struct.unpack_from(fmt, buf, b + o)
            if not all(x == x and abs(x) < 1e7 for x in p):
                return False
        elif c in NORMAL_CODES or c in TANGENT_CODES:
            try:
                v = decode_vec(c, struct.unpack_from(fmt, buf, b + o))
            except (struct.error, OverflowError, ValueError):
                return False
            if not all(x == x and abs(x) < 1e6 for x in v):
                return False
            ln = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) ** 0.5
            if c in NORMAL_CODES:
                if not (ln == 0 or 0.8 < ln < 1.2):
                    return False
                if ln == 0 and strict:
                    soft = True
                nrm = v
            else:                                   # zero tangents are allowed (files written by older tools)
                if ln != 0:
                    if not 0.9 < ln < 1.1:
                        return False
                    if nrm is not None and abs(sum(nrm[k] * v[k] for k in range(3))) > 0.15:
                        return False
        elif c in UV_CODES:
            for x in struct.unpack_from(fmt, buf, b + o):
                if not (x == x and abs(x) <= 64.0 and (x == 0 or abs(x) > 1e-20)):
                    return False
        elif c == 'W':
            wts = buf[b + o:b + o + 4]
            if not 1 <= sum(wts) <= 255:
                return False
        elif c == 'I':
            if wts is not None and any(w and buf[b + o + k] >= nbones for k, w in enumerate(wts)):
                return False
        o += size
    return 0.5 if soft else True


def _layout_score(layout, buf, off, stride, count, nbones, strict=False):
    n = min(count, 256)
    if n == 0:
        return 0.0
    step = max(1, count // n)
    idx = range(0, count, step)
    good = sum(float(_vertex_ok(layout, buf, off + i * stride, nbones, strict)) for i in idx)
    return good / float(len(idx))


_MOBILE = {20: ['PU'], 24: ['PNU'], 28: ['PNTU', 'PNUC'], 36: ['PNTUWI', 'PNUWIC']}


def _enumerate_layouts(stride, skinned):
    """Every plausible vertex layout of exactly `stride` bytes, in priority order. The field order is fixed
    (P, normal, tangent, [8 opaque bytes], U, [C], [W I]); PC builds just use wider normal/tangent encodings.
    Layouts with opaque 'X' bytes come last so they only win when they fit strictly better than any plain layout."""
    out = []
    for x in ('', 'X'):
        for u in ('U', 'u'):
            for n in ('n', 'N', 'h', 'F', ''):             # '' = no normal (skyboxes: position + UV only)
                for t in ('t', 'T', 'j', 'G', ''):
                    if n == '' and t != '':
                        continue
                    # only combinations a real platform uses: PS4 = 8-bit normal/tangent + half UV;
                    # PC = wide normal/tangent (or 8 opaque bytes) + float UV; mobile = 8-bit + float UV
                    wide = any(k in 'nhFtjG' for k in n + t) or x == 'X'
                    if u == 'u' and (wide or x == 'X'):
                        continue
                    for c in ('', 'C'):
                        lay = 'P' + n + t + x + u + ('WI' if skinned else '') + c      # colour last, as in 'PNUWIC'
                        if layout_stride(lay) == stride and lay not in out:
                            out.append(lay)
    return out


def _platform_of_layout(lay):
    if any(c in WIDE_CODES for c in lay):
        return 'pc'
    return 'ps4' if 'u' in lay else 'mobile'


def detect_layout(buf, off, stride, count, skinned, nbones=0, platform=None):
    """If `platform` ('mobile' | 'pc' | 'ps4') is given, only that platform's layouts are considered.
    Otherwise: mobile layouts keep their original decisions (verified on 961 files). A PC / unknown layout replaces the
    mobile choice only when it fits the data clearly better under the strict score; a file the mobile layouts could
    always read is never turned into an error."""
    if stride == 32:
        mobile = ['PNUWI'] if skinned else ['PNTUC']
    else:
        mobile = list(_MOBILE.get(stride, []))
    if platform:
        pool = [c for c in mobile + _enumerate_layouts(stride, skinned) if _platform_of_layout(c) == platform]
        if platform != 'mobile':           # fields a platform did not change are shared with mobile (e.g. no-normal skyboxes)
            pool += [c for c in mobile if c not in pool and not any(k in c for k in 'NT') and platform == 'pc'
                     or (c not in pool and platform == 'ps4' and 'U' not in c)]
        bestp, bs = None, -1.0
        for c in dict.fromkeys(pool):
            sc = _layout_score(c, buf, off, stride, count, nbones, strict=True)
            if bestp is None or sc > bs + 1e-9:
                bestp, bs = c, sc
        if bestp is not None and bs >= 0.6:
            return bestp
        # fields a platform did not widen keep the plain (mobile) layout: fall back to it rather than failing
        fb_best, fbs = None, -1.0
        for c in mobile:
            sc = _layout_score(c, buf, off, stride, count, nbones, strict=True)
            if fb_best is None or sc > fbs + 1e-9:
                fb_best, fbs = c, sc
        if fb_best is not None and (bestp is None or (fbs >= 0.6 and fbs > bs + 0.2)):
            return fb_best
        if bestp is None:
            raise ValueError("stride %d is not a %s vertex format" % (stride, platform))
        return bestp
    mbest, ms = None, -1.0
    for c in mobile:                                 # an alternative must be strictly more plausible to win
        sc = _layout_score(c, buf, off, stride, count, nbones)
        if mbest is None or sc > ms + 1e-9:
            mbest, ms = c, sc
    # PC / unknown candidates, scored strictly (zero normals only half plausible)
    best, best_s = None, -1.0
    for c in _enumerate_layouts(stride, skinned):
        if c in mobile:
            continue
        sc = _layout_score(c, buf, off, stride, count, nbones, strict=True)
        if best is None or sc > best_s + 1e-9:
            best, best_s = c, sc
    if mbest is not None:
        m_strict = _layout_score(mbest, buf, off, stride, count, nbones, strict=True)
        if ms >= 0.6:
            # the mobile reading is plausible: switch only if a wide layout is clearly the better explanation
            if best is not None and best_s >= 0.9 and best_s > m_strict + 0.3:
                return best
            return mbest
        if best is not None and best_s >= 0.6 and best_s > ms + 0.2:
            return best
        return mbest
    if best is not None and best_s >= 0.6:
        return best
    raise ValueError("unsupported vertex format (stride %d); no known layout fits the data" % stride)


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
        s.xtra = []                          # 8 opaque bytes per vertex ('X' field, PC builds)
        s.indices = []
        s.vb_off = s.ib_off = 0              # where the data sat in the file it was read from (for PMR checks)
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

def read_model(d, platform=None):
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
    m.tail_off = tail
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
        lay = detect_layout(d, vo, stride, nv, skinned, len(m.bones) if m.bones else 0, platform)
        g = Group(lay)
        g.vb_off, g.ib_off = vo, io
        for i in range(nv):
            b = vo + i * stride
            for c in lay:
                fmt, size = CODEC[c]
                v = struct.unpack_from(fmt, d, b)
                if c == 'P': g.pos.append(v)
                elif c in NORMAL_CODES: g.nor.append(v)
                elif c in TANGENT_CODES: g.tan.append(v)
                elif c in UV_CODES: g.uv.append(v)
                elif c == 'C': g.col.append(v)
                elif c == 'W': g.wgt.append(v)
                elif c == 'I': g.idx.append(v)
                elif c == 'X': g.xtra.append(v[0])
                b += size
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
                fmt = CODEC[c][0]
                if c == 'P': out.extend(struct.pack(fmt, *g.pos[i]))
                elif c in NORMAL_CODES: out.extend(struct.pack(fmt, *g.nor[i]))
                elif c in TANGENT_CODES: out.extend(struct.pack(fmt, *g.tan[i]))
                elif c in UV_CODES:
                    out.extend(struct.pack(fmt, *(g.uv[i] if c == 'U' else [max(-65504.0, min(65504.0, float(x))) for x in g.uv[i]])))
                elif c == 'C': out.extend(struct.pack(fmt, *g.col[i]))
                elif c == 'W': out.extend(struct.pack(fmt, *g.wgt[i]))
                elif c == 'I': out.extend(struct.pack(fmt, *g.idx[i]))
                elif c == 'X': out.extend(struct.pack(fmt, g.xtra[i]))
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
        if uv_code(g.layout):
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
