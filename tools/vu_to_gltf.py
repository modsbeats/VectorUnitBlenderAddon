#!/usr/bin/env python3
"""
Vector Unit model (+ animations) -> glTF 2.0 binary (.glb)            v8

  python vu_to_gltf.py model.vap [anim1.vap anim2.vap ...] [-o out.glb] [--platform mobile|pc|ps4]

Works on the extension-less files too (.bin / .vap / .sdb / .nfc / .dat) - the type is detected from the content.
Uses the same readers as the Blender add-on (vu_format.py / vu_anim.py must sit next to this script).

What was wrong in the old script and is fixed here
  * bone rotations are int16 X,Y,Z,W in the engine's row-vector (transposed) convention: the old script had the
    component order right but not the conjugate, so every bone axis was mirrored
  * the engine's V=0 is the TOP of the texture, exactly like glTF, so UVs are NOT flipped
  * engine data is Z-up: a root node turns it into glTF's Y-up (Blender's importer turns it back into Z-up)
  * every vertex layout / multi-mesh / multi-chunk / multi-material file is read by the tested parser
  * skeleton joints use local TRS values (not matrices); inverse bind matrices are exact
  * animations (local transforms, 30 fps) are written as glTF animation channels
"""
import json
import math
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vu_format as F          # noqa: E402
import vu_anim as AN           # noqa: E402

FPS = 30.0
ZUP_TO_YUP = (-math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5))        # -90 degrees about X (x,y,z,w)


def _pad4(b, fill=b'\0'):
    return b + fill * ((4 - len(b) % 4) % 4)


class Glb:
    def __init__(self):
        self.nodes, self.meshes, self.materials, self.accessors, self.views = [], [], [], [], []
        self.skins, self.animations = [], []
        self.blob = bytearray()

    def view(self, data, target=None):
        while len(self.blob) % 4:
            self.blob.append(0)
        v = {'buffer': 0, 'byteOffset': len(self.blob), 'byteLength': len(data)}
        if target:
            v['target'] = target
        self.blob += data
        self.views.append(v)
        return len(self.views) - 1

    def accessor(self, data, comp, count, typ, target=None, mn=None, mx=None, normalized=False):
        a = {'bufferView': self.view(data, target), 'componentType': comp, 'count': count, 'type': typ}
        if mn is not None:
            a['min'], a['max'] = [float(x) for x in mn], [float(x) for x in mx]
        if normalized:
            a['normalized'] = True
        self.accessors.append(a)
        return len(self.accessors) - 1

    def write(self, path):
        gltf = {'asset': {'version': '2.0', 'generator': 'vu_to_gltf.py v8'}, 'scene': 0,
                'scenes': [{'nodes': [0]}], 'nodes': self.nodes, 'meshes': self.meshes, 'materials': self.materials,
                'accessors': self.accessors, 'bufferViews': self.views,
                'buffers': [{'byteLength': len(_pad4(bytes(self.blob)))}]}
        if self.skins:
            gltf['skins'] = self.skins
        if self.animations:
            gltf['animations'] = self.animations
        js = _pad4(json.dumps(gltf, separators=(',', ':')).encode('utf-8'), b' ')
        bn = _pad4(bytes(self.blob))
        with open(path, 'wb') as f:
            f.write(struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(bn)))
            f.write(struct.pack('<II', len(js), 0x4E4F534A) + js)
            f.write(struct.pack('<II', len(bn), 0x004E4942) + bn)


def _trs(M):
    """4x4 -> (translation, quaternion x,y,z,w, scale)"""
    p, R, s = AN.decompose(np.asarray(M, dtype=np.float64))
    w, x, y, z = AN.mat3_to_quat(R)
    return [float(c) for c in p], [x, y, z, w], [float(c) for c in s]


def _group_vertex_arrays(g):
    """Per-group float arrays for the glTF attributes."""
    n = g.nverts
    pos = np.array(g.pos, dtype=np.float32).reshape(n, 3)
    out = {'POSITION': pos}
    if g.nor:
        nc = F.normal_code(g.layout)                                                  # 8-bit, 16-bit, half or float
        nor = np.array([F.decode_vec(nc, v) for v in g.nor], dtype=np.float64)
        l = np.linalg.norm(nor, axis=1, keepdims=True); l[l == 0] = 1
        out['NORMAL'] = (nor / l).astype(np.float32)
    if g.tan:
        tc = F.tangent_code(g.layout)
        t = np.array([F.decode_vec(tc, v) for v in g.tan], dtype=np.float64)
        l = np.linalg.norm(t, axis=1, keepdims=True); l[l == 0] = 1
        t = t / l
        out['TANGENT'] = np.concatenate([t, np.ones((n, 1))], axis=1).astype(np.float32)
    if g.uv:
        out['TEXCOORD_0'] = np.array(g.uv, dtype=np.float32).reshape(n, 2)            # engine V=0 is the top, like glTF
    if g.col:
        out['COLOR_0'] = (np.array(g.col, dtype=np.float32) / 255.0).reshape(n, 4)
    if g.wgt:
        w = np.array(g.wgt, dtype=np.float32)
        s = w.sum(axis=1, keepdims=True); s[s == 0] = 1
        out['WEIGHTS_0'] = w / s
        out['JOINTS_0'] = np.array(g.idx, dtype=np.uint16).reshape(n, 4)
    return out


def convert(model_path, anim_paths, out_path, platform=None):
    with open(model_path, 'rb') as fh:
        model = F.read_model(fh.read(), platform)
    F.validate_model(model)
    G = Glb()

    # node 0: root that turns the engine's Z-up into glTF's Y-up
    G.nodes.append({'name': 'VU_ZUp_to_YUp', 'rotation': list(ZUP_TO_YUP), 'children': []})
    root_children = G.nodes[0]['children']

    # ---- skeleton
    joint_nodes, skin_index = [], None
    if model.animated:
        world, local = AN.bind_matrices(model.bones)
        base = len(G.nodes)
        for i, b in enumerate(model.bones):
            t, q, s = _trs(local[i])
            G.nodes.append({'name': b.name, 'translation': t, 'rotation': q, 'scale': s})
            joint_nodes.append(base + i)
        for i, b in enumerate(model.bones):
            if b.parent >= 0:
                G.nodes[base + b.parent].setdefault('children', []).append(base + i)
            else:
                root_children.append(base + i)
        ibm = b''.join(struct.pack('<16f', *np.linalg.inv(w).T.flatten()) for w in world)       # column-major
        ibm_acc = G.accessor(ibm, 5126, len(world), 'MAT4')
        G.skins.append({'name': 'VU_Skin', 'inverseBindMatrices': ibm_acc, 'joints': joint_nodes,
                        'skeleton': joint_nodes[0]})
        skin_index = 0

    # ---- materials
    for name in model.materials:
        G.materials.append({'name': name, 'doubleSided': True,
                            'pbrMetallicRoughness': {'baseColorFactor': [0.8, 0.8, 0.8, 1.0], 'metallicFactor': 0.0,
                                                     'roughnessFactor': 0.9}})

    # ---- geometry: one glTF mesh per VU mesh, one primitive per chunk
    group_cache = {}
    def group_attrs(gi):
        if gi in group_cache:
            return group_cache[gi]
        g = model.groups[gi]
        arrays = _group_vertex_arrays(g)
        acc = {}
        for key, arr in arrays.items():
            comp = 5123 if key == 'JOINTS_0' else 5126
            typ = {'POSITION': 'VEC3', 'NORMAL': 'VEC3', 'TANGENT': 'VEC4', 'TEXCOORD_0': 'VEC2', 'COLOR_0': 'VEC4',
                   'WEIGHTS_0': 'VEC4', 'JOINTS_0': 'VEC4'}[key]
            mn = arr.min(axis=0) if key == 'POSITION' else None
            mx = arr.max(axis=0) if key == 'POSITION' else None
            acc[key] = G.accessor(arr.tobytes(), comp, len(arr), typ, 34962, mn, mx)
        group_cache[gi] = acc
        return acc

    mesh_nodes = []
    for mi, me in enumerate(model.meshes):
        prims = []
        for ch in me.chunks:
            g = model.groups[ch.group]
            idx = np.array(g.indices[ch.istart:ch.istart + 3 * ch.ntri], dtype=np.uint16)
            if len(idx) == 0:
                continue
            ia = G.accessor(idx.tobytes(), 5123, len(idx), 'SCALAR', 34963)
            prims.append({'attributes': dict(group_attrs(ch.group)), 'indices': ia, 'mode': 4,
                          'material': min(ch.material, len(G.materials) - 1)})
        G.meshes.append({'name': me.name.strip('|').replace('|', '_') or 'mesh_%d' % mi, 'primitives': prims})
        mesh_nodes.append(len(G.meshes) - 1)

    if model.animated:
        for mi, m in enumerate(mesh_nodes):
            G.nodes.append({'name': 'MeshNode_%d' % mi, 'mesh': m, 'skin': skin_index})
            root_children.append(len(G.nodes) - 1)
    else:
        # static: rebuild the node tree (transforms as stored)
        idx_of = {}
        for i, n in enumerate(model.nodes):
            node = {'name': n.name}
            M = np.array(n.matrix, dtype=np.float64).reshape(4, 4).T                      # file stores row vectors
            if not np.allclose(M, np.eye(4)):
                node['matrix'] = [float(x) for x in M.T.flatten()]
            if n.mesh >= 0:
                node['mesh'] = mesh_nodes[n.mesh]
            G.nodes.append(node)
            idx_of[i] = len(G.nodes) - 1
        for i, n in enumerate(model.nodes):
            if n.parent >= 0:
                G.nodes[idx_of[n.parent]].setdefault('children', []).append(idx_of[i])
            else:
                root_children.append(idx_of[i])

    # ---- animations (local TRS per bone, 30 fps)
    for ap in anim_paths:
        if not model.animated:
            print("skipping %s: the model has no skeleton" % ap)
            continue
        with open(ap, 'rb') as fh:
            a = AN.read_animation(fh.read())
        if a.nbones != len(model.bones):
            print("skipping %s: drives %d bones, model has %d" % (ap, a.nbones, len(model.bones)))
            continue
        times = (np.arange(a.nframes, dtype=np.float32) / FPS)
        t_acc = G.accessor(times.tobytes(), 5126, a.nframes, 'SCALAR', None, [times.min()], [times.max()])
        eff = AN.effective_locals(a, model.bones)          # absent channels = bind pose, additive channels composed on it
        samplers, channels = [], []
        for b in range(a.nbones):
            pos = np.zeros((a.nframes, 3), np.float32); xyzw = np.zeros((a.nframes, 4), np.float64); scl = np.ones((a.nframes, 3), np.float32)
            for f in range(a.nframes):
                p, R, s = AN.decompose(eff[f][b])
                w, x, y, z = AN.mat3_to_quat(R)
                q = np.array([x, y, z, w])
                if f and np.dot(q, xyzw[f - 1]) < 0:                                     # keep the shortest path
                    q = -q
                pos[f], xyzw[f], scl[f] = p, q, s
            for path, arr, typ in (('translation', pos, 'VEC3'), ('rotation', xyzw.astype(np.float32), 'VEC4'),
                                   ('scale', scl, 'VEC3')):
                acc = G.accessor(np.ascontiguousarray(arr).tobytes(), 5126, a.nframes, typ)
                samplers.append({'input': t_acc, 'output': acc, 'interpolation': 'LINEAR'})
                channels.append({'sampler': len(samplers) - 1, 'target': {'node': joint_nodes[b], 'path': path}})
        G.animations.append({'name': os.path.splitext(os.path.basename(ap))[0], 'samplers': samplers,
                             'channels': channels})

    G.write(out_path)
    print("wrote %s: %d mesh(es), %d bone(s), %d animation(s)" % (out_path, len(G.meshes), len(model.bones or []),
                                                                  len(G.animations)))
    return out_path


if __name__ == '__main__':
    args = [a for a in sys.argv[1:]]
    out = None
    plat = None
    if '-o' in args:
        i = args.index('-o'); out = args[i + 1]; del args[i:i + 2]
    if '--platform' in args:
        i = args.index('--platform'); plat = args[i + 1]; del args[i:i + 2]
    if not args:
        print(__doc__)
        sys.exit(1)
    convert(args[0], args[1:], out or os.path.splitext(args[0])[0] + '.glb', plat)
