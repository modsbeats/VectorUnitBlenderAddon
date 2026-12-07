#!/usr/bin/env python3
"""
vu_tool.py - inspect / convert Vector Unit (Beach Buggy Racing engine) assets.  The file type is detected from the
content, so .vap / .sdb / .nfc / .dat / .bin / .vuj all work.

  vu_tool.py info      FILE                     what is this file?  (counts, sizes, layout)
  vu_tool.py to-json   FILE [OUT.json]          Template / Project / DB (VUJB), Material, Animation -> editable JSON
  vu_tool.py from-json OUT.json  FILE           JSON -> original binary format (byte-exact when unedited)
  vu_tool.py to-glb    MODEL [ANIM ...] [-o X]  model (+ animations) -> glTF 2.0 (.glb)

Supported: render models (static / skinned), collision meshes, animations, VUJB (templates, projects, DB),
materials. Textures, fonts, audio, water maps etc. are not decoded (reported by `info`).
"""
import base64
import json
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vu_format as F          # noqa: E402
import vu_collision as C       # noqa: E402
import vu_anim as AN           # noqa: E402
import vu_json as J            # noqa: E402
import vu_material as MAT      # noqa: E402


def detect(data):
    """-> (kind, parsed) ; kind in vujb / collision / model / animation / material / unknown"""
    if data[:4] == b'VUJB' or data[4:8] == b'VUJB':
        try:
            return 'vujb', J.loads(data)
        except Exception:
            pass
    for kind, fn in (('collision', C.read_collision), ('model', F.read_model), ('animation', AN.read_animation),
                     ('material', MAT.read_material)):
        try:
            return kind, fn(data)
        except Exception:
            continue
    return 'unknown', None


def describe(kind, obj, data):
    if kind == 'vujb':
        v, meta = obj
        def count(x):
            if isinstance(x, dict): return 1 + sum(count(i) for i in x.values())
            if isinstance(x, list): return 1 + sum(count(i) for i in x)
            return 1
        top = list(v.keys())[:8] if isinstance(v, dict) else type(v).__name__
        return "VUJB binary JSON  (%s)  %d values; top-level: %s; trailer %d bytes" % (
            'size-prefixed' if meta['prefix'] else 'raw', count(v), top, len(meta['trailer']))
    if kind == 'collision':
        return "collision mesh: %d vertices, %d triangles, %d material(s) %s, BVH nodes %d" % (
            len(obj.verts), obj.ntri, len(obj.mats), [m[0] for m in obj.mats], len(obj.nodes))
    if kind == 'model':
        gl = ", ".join("%s(%d v)" % (g.layout, g.nverts) for g in obj.groups)
        extra = "skeleton %d bones" % len(obj.bones) if obj.animated else "%d node(s)" % len(obj.nodes)
        return "render model: %d mesh(es), %d group(s) [%s], materials %s, %s" % (
            len(obj.meshes), len(obj.groups), gl, obj.materials, extra)
    if kind == 'animation':
        return "animation: %d bones x %d frames (%.1f s at 30 fps), loop flag %d" % (
            obj.nbones, obj.nframes, obj.nframes / 30.0, obj.flag)
    if kind == 'material':
        return "material: shaders of %d/%d/%d chars, %d parameter bytes, strings %s" % (
            len(obj['shaders'][0]), len(obj['shaders'][1]), len(obj['shaders'][2]), len(obj['rest']),
            MAT.to_json_obj(obj)['info_strings_in_parameters'][:6])
    return "unknown / not decoded (%d bytes)  - textures, fonts, audio, water maps ... are not supported yet" % len(data)


def to_json(path, out=None):
    data = open(path, 'rb').read()
    kind, obj = detect(data)
    if kind == 'vujb':
        v, meta = obj
        doc = {'vu_type': 'vujb', 'size_prefix': meta['prefix'],
               'trailer_base64': base64.b64encode(meta['trailer']).decode('ascii'), 'data': json.loads(J.to_json(v))}
    elif kind == 'material':
        doc = MAT.to_json_obj(obj)
    elif kind == 'animation':
        doc = {'vu_type': 'animation', 'bones': obj.nbones, 'frames': obj.nframes, 'fps': 30, 'loop_flag': obj.flag,
               'bbox': list(obj.bbox),
               'note': 'positions are parent-relative; quaternions are raw int16 W,X,Y,Z (/32767)',
               'pos': obj.pos.tolist(), 'quat_raw': obj.quat.tolist(), 'scale': obj.scale.tolist()}
    else:
        raise SystemExit("to-json supports Template/Project/DB, Material and Animation files (this is: %s)" % kind)
    out = out or os.path.splitext(path)[0] + '.json'
    with open(out, 'w', encoding='utf-8') as fh:
        json.dump(doc, fh, indent=1, ensure_ascii=False)
    print("wrote", out)


def from_json(src, out):
    doc = json.load(open(src, encoding='utf-8'))
    t = doc.get('vu_type')
    if t == 'vujb':
        v = J.from_json(json.dumps(doc['data']))
        data = J.dumps(v, {'prefix': doc['size_prefix'], 'trailer': base64.b64decode(doc['trailer_base64'])})
    elif t == 'material':
        data = MAT.write_material(MAT.from_json_obj(doc))
    elif t == 'animation':
        import numpy as np
        a = AN.Animation(doc['bones'])
        a.pos = np.array(doc['pos'], dtype=np.float32).reshape(doc['frames'], doc['bones'], 3)
        a.quat = np.array(doc['quat_raw'], dtype=np.int16).reshape(doc['frames'], doc['bones'], 4)
        a.scale = np.array(doc['scale'], dtype=np.float32).reshape(doc['frames'], doc['bones'], 3)
        a.bbox = tuple(doc['bbox']); a.flag = doc['loop_flag']
        AN.validate_animation(a)
        data = AN.write_animation(a)
    else:
        raise SystemExit("unrecognised JSON (missing vu_type)")
    open(out, 'wb').write(data)
    print("wrote", out, "(%d bytes)" % len(data))


def main(argv):
    if len(argv) < 2 or argv[0] not in ('info', 'to-json', 'from-json', 'to-glb'):
        print(__doc__); return 1
    cmd = argv[0]
    if cmd == 'info':
        for p in argv[1:]:
            data = open(p, 'rb').read(); kind, obj = detect(data)
            print("%s: %s" % (p, describe(kind, obj, data)))
    elif cmd == 'to-json':
        to_json(argv[1], argv[2] if len(argv) > 2 else None)
    elif cmd == 'from-json':
        from_json(argv[1], argv[2])
    elif cmd == 'to-glb':
        import vu_to_gltf
        args = argv[1:]; out = None
        if '-o' in args:
            i = args.index('-o'); out = args[i + 1]; del args[i:i + 2]
        vu_to_gltf.convert(args[0], args[1:], out or os.path.splitext(args[0])[0] + '.glb')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
