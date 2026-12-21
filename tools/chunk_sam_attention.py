"""Rewrite SAM's vision encoder (ONNX, as exported by Transformers.js / Optimum) so its global
attention runs in slices of query rows instead of all at once.

SAM's global-attention layers build a [heads, 4096, 4096] score matrix (805 MB in float32 for 12
heads) and keep two of them alive (scores + softmax), so a phone's browser tab runs out of memory.
Each query row of attention is independent of the others: softmax(q_i K^T + rel_i) V. Doing the
rows in slices and joining the results gives the same numbers with a fraction of the memory.

  python3 tools/chunk_sam_attention.py vision_encoder.onnx out.onnx [rows per slice, default 8]

The rows are rows of the 64 x 64 patch grid: 8 rows = 512 queries, a [12, 512, 4096] slice (100 MB).
"""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper


def probe(m):
    """The [heads, H, W, H] shapes of each layer's rel-pos terms, from one run (input size is fixed)."""
    import onnxruntime as ort
    p = onnx.load_from_string(m.SerializeToString())
    names = [n.output[0] for n in p.graph.node if n.op_type == 'Einsum']
    for o in names:
        p.graph.output.append(helper.make_empty_tensor_value_info(o))
    so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    s = ort.InferenceSession(p.SerializeToString(), so, providers=['CPUExecutionProvider'])
    i = s.get_inputs()[0]
    outs = s.run(names, {i.name: np.zeros((1, 3, 1024, 1024), np.float32)})
    return {n: o.shape for n, o in zip(names, outs)}


def main(src, dst, rows=8):
    m = onnx.load(src)
    ein = probe(m)
    g = m.graph
    by_out = {o: n for n in g.node for o in n.output}
    users = {}
    for n in g.node:
        for i in n.input:
            users.setdefault(i, []).append(n)
    const = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    for n in g.node:
        if n.op_type == 'Constant':
            const[n.output[0]] = numpy_helper.to_array(n.attribute[0].t)

    def c(name, arr):
        g.initializer.append(numpy_helper.from_array(np.asarray(arr, dtype=np.int64), name))
        return name

    done = 0
    for sm_name in [n.name for n in g.node if n.op_type == 'Softmax']:
        # (found again by name: the node list is rebuilt, as copies, after each layer)
        sm = next(n for n in g.node if n.name == sm_name)
        pre = sm.name.rsplit('/', 1)[0] + '/'
        # the chain: MatMul(Q, K^T) -> Reshape [h,H,W,H,W] -> Add rel_h -> Add rel_w -> Reshape -> Softmax -> (Cast) -> MatMul(., V)
        r6 = by_out[sm.input[0]]
        a3 = by_out[r6.input[0]]
        a2 = by_out[a3.input[0]]
        r5 = by_out[a2.input[0]]
        mm = by_out[r5.input[0]]
        if not (r6.op_type == 'Reshape' and a3.op_type == 'Add' and a2.op_type == 'Add' and r5.op_type == 'Reshape' and mm.op_type == 'MatMul'):
            continue
        # rel_h comes from an Einsum (through an Unsqueeze): [heads, H, W, H]
        e = by_out[a2.input[1]]
        while e.op_type != 'Einsum':
            e = by_out[e.input[0]]
        nh, H, W, _ = ein[e.output[0]]
        shape5 = [nh, H, W, H, W]
        if H * W < 1024:
            continue  # a windowed layer: small already
        casts, x = [], users[sm.output[0]][0]
        while x.op_type == 'Cast':
            casts.append(x); x = users[x.output[0]][0]
        mm2 = x
        assert mm2.op_type == 'MatMul', mm2.op_type
        Q, KT = mm.input
        V = mm2.input[1]
        rel_h, rel_w = a2.input[1], a3.input[1]
        out = mm2.output[0]
        axis = next((a.i for a in sm.attribute if a.name == 'axis'), -1)
        new, parts = [], []
        for s in range(0, H, rows):
            e = min(H, s + rows)
            t = f'{pre}chunk{s}_'
            new += [
                helper.make_node('Slice', [Q, c(t + 'q0', [s * W]), c(t + 'q1', [e * W]), c(t + 'ax1', [1])], [t + 'q'], name=t + 'SliceQ'),
                helper.make_node('MatMul', [t + 'q', KT], [t + 's'], name=t + 'MatMul'),
                helper.make_node('Reshape', [t + 's', c(t + 'shape5', [shape5[0], e - s, W, H, W])], [t + 's5'], name=t + 'Reshape5'),
                helper.make_node('Slice', [rel_h, c(t + 'h0', [s]), c(t + 'h1', [e]), t + 'ax1'], [t + 'rh'], name=t + 'SliceRelH'),
                helper.make_node('Slice', [rel_w, t + 'h0', t + 'h1', t + 'ax1'], [t + 'rw'], name=t + 'SliceRelW'),
                helper.make_node('Add', [t + 's5', t + 'rh'], [t + 'a'], name=t + 'AddH'),
                helper.make_node('Add', [t + 'a', t + 'rw'], [t + 'b'], name=t + 'AddW'),
                helper.make_node('Reshape', [t + 'b', c(t + 'shape3', [shape5[0], (e - s) * W, H * W])], [t + 'b3'], name=t + 'Reshape3'),
                helper.make_node('Softmax', [t + 'b3'], [t + 'p'], name=t + 'Softmax', axis=axis),
            ]
            p = t + 'p'
            for k, cast in enumerate(casts):
                new.append(helper.make_node('Cast', [p], [t + f'pc{k}'], name=t + f'Cast{k}', to=next(a.i for a in cast.attribute if a.name == 'to')))
                p = t + f'pc{k}'
            new.append(helper.make_node('MatMul', [p, V], [t + 'o'], name=t + 'MatMulV'))
            parts.append(t + 'o')
        new.append(helper.make_node('Concat', parts, [out], name=pre + 'chunkConcat', axis=1))
        # put the new nodes where the old chain was (keeps the order sensible), drop the old ones
        old = {id(x) for x in (mm, r5, a2, a3, r6, sm, mm2, *casts)}
        at = list(g.node).index(mm2)
        keep = [n for n in g.node if id(n) not in old]
        at = sum(1 for n in list(g.node)[:at] if id(n) not in old)
        del g.node[:]
        g.node.extend(keep[:at] + new + keep[at:])
        by_out = {o: n for n in g.node for o in n.output}
        users = {}
        for n in g.node:
            for i in n.input:
                users.setdefault(i, []).append(n)
        done += 1
        print(f'{pre}: {H}x{W} grid in {len(parts)} slices')
    # Reshape_5's old shape constant may now be unused; harmless
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    print('global attention layers sliced:', done)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8)
