"""
VUJB - the engine's binary JSON container (VuTemplateAsset, VuProjectAsset, VuDBAsset).
Pure Python. Round-trips byte-exactly. Convert to/from ordinary JSON with to_json()/from_json().

  [optional u32 LE payload size   (Template/Project assets only)]
  'VUJB' ; u32 BE version(=1)
  value :=  u32 BE type , payload        (all integers/floats big endian)
     0 null                      -
     1 int    i32                (and for 7: i64)
     2 float  f32
     3 bool   u8                 (0/1)
     4 string u32 len , bytes    (UTF-8, no terminator)
     5 array  u32 count , value*
     6 object u32 count , (u32 keylen , key bytes , value)*
     8 blob   u32 byteLength , bytes   (e.g. vertex colour arrays)
"""
import struct
import json
import base64

T_NULL, T_INT, T_FLOAT, T_BOOL, T_STRING, T_ARRAY, T_OBJECT = range(7)
T_BLOB = 8


class Tagged:
    """A value whose exact type tag must be preserved (kept for rare tags: bool / int64 / unknown)."""
    def __init__(self, tag, value):
        self.tag, self.value = tag, value
    def __repr__(self):
        return "Tagged(%d,%r)" % (self.tag, self.value)
    def __eq__(self, o):
        return isinstance(o, Tagged) and (self.tag, self.value) == (o.tag, o.value)


class Blob:
    """Raw binary value (tag 8)."""
    def __init__(self, data):
        self.data = bytes(data)
    def __repr__(self):
        return "Blob(%d bytes)" % len(self.data)
    def __eq__(self, o):
        return isinstance(o, Blob) and self.data == o.data


class _R:
    def __init__(self, d, o):
        self.d, self.o = d, o
    def u32(self):
        v = struct.unpack_from('>I', self.d, self.o)[0]; self.o += 4; return v
    def i32(self):
        v = struct.unpack_from('>i', self.d, self.o)[0]; self.o += 4; return v
    def u8(self):
        v = self.d[self.o]; self.o += 1; return v
    def f32(self):
        v = struct.unpack_from('>f', self.d, self.o)[0]; self.o += 4; return v
    def bytes(self, n):
        if n > len(self.d) - self.o:
            raise ValueError("length runs past the end of the file")
        v = self.d[self.o:self.o + n]; self.o += n; return v


def _read_value(r, depth=0):
    if depth > 200:
        raise ValueError("nesting too deep")
    t = r.u32()
    if t == T_NULL:
        return None
    if t == T_INT:
        return r.i32()
    if t == T_FLOAT:
        return r.f32()
    if t == T_BOOL:
        v = r.u8()
        return bool(v) if v in (0, 1) else Tagged(T_BOOL, v)
    if t == T_STRING:
        return r.bytes(r.u32()).decode('utf-8')
    if t == T_BLOB:
        return Blob(r.bytes(r.u32()))
    if t == T_ARRAY:
        n = r.u32()
        if n > len(r.d) - r.o:
            raise ValueError("array count runs past the end of the file")
        return [_read_value(r, depth + 1) for _ in range(n)]
    if t == T_OBJECT:
        n = r.u32()
        if n > len(r.d) - r.o:
            raise ValueError("object count runs past the end of the file")
        obj = {}
        for _ in range(n):
            k = r.bytes(r.u32()).decode('utf-8')
            obj[k] = _read_value(r, depth + 1)
        return obj
    raise ValueError("unknown VUJB type tag %d at offset %d" % (t, r.o - 4))


def loads(data):
    """-> (value, meta) ; meta = {'prefix': bool, 'trailer': bytes} so dumps() can rebuild the file exactly."""
    prefix = data[:4] != b'VUJB'
    o = 4 if prefix else 0
    if data[o:o + 4] != b'VUJB':
        raise ValueError("not a VUJB file")
    end = len(data)
    if prefix:
        size = struct.unpack_from('<I', data, 0)[0]
        if size > len(data) - 4:
            raise ValueError("bad size prefix")
        end = 4 + size
    r = _R(data[:end], o + 4)
    ver = r.u32()
    if ver != 1:
        raise ValueError("unsupported VUJB version %d" % ver)
    v = _read_value(r)
    if r.o != end:
        raise ValueError("%d unread bytes inside the payload" % (end - r.o))
    return v, {'prefix': prefix, 'trailer': bytes(data[end:])}


def _write_value(out, v):
    if v is None:
        out += struct.pack('>I', T_NULL)
    elif isinstance(v, Tagged):
        out += struct.pack('>IB', v.tag, v.value)
    elif isinstance(v, Blob):
        out += struct.pack('>II', T_BLOB, len(v.data)) + v.data
    elif isinstance(v, bool):
        out += struct.pack('>IB', T_BOOL, 1 if v else 0)
    elif isinstance(v, int):
        out += struct.pack('>Ii', T_INT, v)
    elif isinstance(v, float):
        out += struct.pack('>If', T_FLOAT, v)
    elif isinstance(v, str):
        b = v.encode('utf-8'); out += struct.pack('>II', T_STRING, len(b)) + b
    elif isinstance(v, list):
        out += struct.pack('>II', T_ARRAY, len(v))
        for x in v:
            _write_value(out, x)
    elif isinstance(v, dict):
        out += struct.pack('>II', T_OBJECT, len(v))
        for k, x in v.items():
            kb = k.encode('utf-8'); out += struct.pack('>I', len(kb)) + kb
            _write_value(out, x)
    else:
        raise TypeError("cannot store %r" % type(v))


def dumps(value, meta=None):
    meta = meta or {'prefix': True, 'trailer': b''}
    body = bytearray(b'VUJB' + struct.pack('>I', 1))
    _write_value(body, value)
    body = bytes(body)
    head = struct.pack('<I', len(body)) if meta['prefix'] else b''
    return head + body + meta['trailer']


# ---- ordinary JSON <-> value tree
def to_json(value, indent=1):
    def conv(v):
        if isinstance(v, Tagged):
            return {"$tag": v.tag, "$value": v.value}
        if isinstance(v, Blob):
            return {"$blob": base64.b64encode(v.data).decode('ascii')}
        if isinstance(v, bool):
            return v
        if isinstance(v, list):
            return [conv(x) for x in v]
        if isinstance(v, dict):
            return {k: conv(x) for k, x in v.items()}
        return v
    return json.dumps(conv(value), indent=indent, ensure_ascii=False)


def from_json(text):
    def conv(v):
        if isinstance(v, dict):
            if set(v) == {"$tag", "$value"}:
                return Tagged(v["$tag"], v["$value"])
            if set(v) == {"$blob"}:
                return Blob(base64.b64decode(v["$blob"]))
            return {k: conv(x) for k, x in v.items()}
        if isinstance(v, list):
            return [conv(x) for x in v]
        return v
    return conv(json.loads(text))
