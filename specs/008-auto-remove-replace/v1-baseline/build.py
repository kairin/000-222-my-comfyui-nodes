import json, sys, copy
sys.path.insert(0, '.')
OI = json.load(open('../oi.json'))
BASE = json.load(open('../ido/Edit_Image_Edit_Ideogram_4.6.json'))
SYS_PLAN = open('sysprompt.txt').read().strip()
SYS_DESC = open('sysdesc.txt').read().strip()

WIDGET_T = {'INT', 'FLOAT', 'STRING', 'BOOLEAN'}

NODES = {}      # key -> spec
ORDER = []
GROUPS = []


def n(key, typ, title=None, pos=(0, 0), size=None, vals=None, links=None, mt=None, color=None, mode=0):
    NODES[key] = dict(key=key, type=typ, title=title, pos=list(pos), size=size, vals=vals or {}, links=links or {}, mt=mt, color=color, mode=mode)
    ORDER.append(key)


def group(title, keys, color='#3f789e'):
    GROUPS.append((title, keys, color))


# ---------- node definitions (inputs/outputs/widgets) ----------
CUSTOM = {
    'ResizeImageMaskNode': dict(
        inputs=[('input', 'IMAGE,MASK', None, False)], outputs=[('resized', 'IMAGE')],
        widgets=['resize_type', 'resize_type.multiple', 'scale_method']),
    'ReferenceMultiLatent': dict(
        inputs=[('positive', 'CONDITIONING', None, False), ('negative', 'CONDITIONING', 7, False), ('vae', 'VAE', 7, False),
                ('images', 'COMFY_AUTOGROW_V3', None, False), ('images.image0', 'IMAGE', 7, False), ('images.image1', 'IMAGE', 7, False)],
        outputs=[('positive', 'CONDITIONING'), ('negative', 'CONDITIONING'), ('empty_latent', 'LATENT')], widgets=['resolution']),
    'ComfySwitchNode': dict(
        inputs=[('switch', 'BOOLEAN', None, True), ('on_false', 'MT', 7, False), ('on_true', 'MT', 7, False)],
        outputs=[('output', 'MT')], widgets=['switch']),
    'PreviewAny': dict(inputs=[('source', '*', None, False)], outputs=[('STRING', 'STRING')], widgets=[]),
    'ImageCompare': dict(inputs=[('image_a', 'IMAGE', 7, False), ('image_b', 'IMAGE', 7, False)], outputs=[], widgets=[]),
    'MarkdownNote': dict(inputs=[], outputs=[], widgets=['text']),
    'SUBGRAPH': dict(inputs=[('saved_images', 'IMAGE', None, False)], outputs=[('details', 'STRING'), ('report', 'STRING'), ('parameters', 'STRING')], widgets=[]),
}
SUBGRAPH_ID = 'd23c2f3a-7a49-4234-b809-fc42b330a826'
UI_ONLY = {'ImageCompare', 'MarkdownNote', 'SUBGRAPH'}


def combo_default(spec):
    o = spec[0]
    if o == 'COMBO': return spec[1]['options'][0]
    if isinstance(o, list): return o[0]
    return None


def defn(node):
    t = node['type']
    if t in CUSTOM:
        c = CUSTOM[t]
        mt = node['mt'] or 'IMAGE'
        sub = lambda x: mt if x == 'MT' else x
        return dict(inputs=[(a, sub(b), s, w) for a, b, s, w in c['inputs']], outputs=[(a, sub(b)) for a, b in c['outputs']],
                    widgets=c['widgets'], defaults={})
    d = OI[t]
    ins = []; wid = []; defaults = {}
    for sect, shape in (('required', None), ('optional', 7)):
        for name, spec in d['input'].get(sect, {}).items():
            typ = spec[0]; opts = spec[1] if len(spec) > 1 else {}
            is_combo = typ == 'COMBO' or isinstance(typ, list)
            is_w = (is_combo or (isinstance(typ,str) and typ in WIDGET_T)) and not opts.get('forceInput')
            ctype = 'COMBO' if is_combo else typ
            ins.append((name, ctype, shape, is_w))
            if is_w:
                wid.append(name)
                dv = combo_default(spec) if is_combo else opts.get('default')
                if dv is None and typ == 'STRING': dv = ''
                if dv is None and typ == 'BOOLEAN': dv = False
                defaults[name] = dv
    names = d.get('output_name') or d['output']
    outs = [(nm, ty) for nm, ty in zip(names, d['output'])]
    # sockets first, then widgets (frontend order)
    ins = [i for i in ins if not i[3]] + [i for i in ins if i[3]]
    return dict(inputs=ins, outputs=outs, widgets=wid, defaults=defaults)


def out_index(node, out):
    d = defn(node)
    if isinstance(out, int): return out
    names = [o[0] for o in d['outputs']]
    return names.index(out)


# ---------- emit ----------
def emit(test=False):
    ids = {k: i + 1 for i, k in enumerate(ORDER)}
    links = []; lid = 0
    fe = {}
    D = {k: defn(NODES[k]) for k in ORDER}
    for k in ORDER:
        nd = NODES[k]; d = D[k]
        mt = nd['mt'] or 'IMAGE'
        e = {'id': ids[k], 'type': nd['type'] if nd['type'] != 'SUBGRAPH' else SUBGRAPH_ID, 'pos': nd['pos'],
             'size': list(nd['size'] or [300, 130]), 'flags': {}, 'order': 0, 'mode': nd['mode'],
             'inputs': [], 'outputs': [], 'properties': {'Node name for S&R': nd['type']}}
        if nd['type'] == 'SUBGRAPH': e['properties'] = {'previewExposures': []}
        if nd['title']: e['title'] = nd['title']
        if nd['color']: e['color'], e['bgcolor'] = nd['color']
        for (name, typ, shape, isw) in d['inputs']:
            inp = {'name': name, 'type': typ, 'link': None}
            if shape: inp['shape'] = shape
            if isw: inp['widget'] = {'name': name}
            e['inputs'].append(inp)
        for (name, typ) in d['outputs']:
            e['outputs'].append({'name': name, 'type': typ, 'links': []})
        wv = []
        for w in d['widgets']:
            v = nd['vals'].get(w, d['defaults'].get(w))
            wv.append(v)
            if nd['type'] == 'RandomNoise' and w == 'noise_seed': wv.append('randomize')
            if nd['type'] == 'LoadImage' and False: pass
        if nd['type'] == 'LoadImage': wv = [nd['vals']['image'], 'image']
        if nd['type'] == 'MarkdownNote': wv = [nd['vals']['text']]
        e['widgets_values'] = wv
        fe[k] = e
    for k in ORDER:
        nd = NODES[k]
        for iname, (sk, out) in nd['links'].items():
            si = out_index(NODES[sk], out)
            e = fe[k]
            ti = [i['name'] for i in e['inputs']].index(iname)
            lid += 1
            typ = fe[sk]['outputs'][si]['type']
            links.append([lid, ids[sk], si, ids[k], ti, typ])
            e['inputs'][ti]['link'] = lid
            fe[sk]['outputs'][si]['links'].append(lid)
    # API
    api = {}
    for k in ORDER:
        nd = NODES[k]
        if nd['type'] in UI_ONLY: continue
        d = D[k]; inp = {}
        for w in d['widgets']:
            if w in nd['links']: continue
            inp[w] = nd['vals'].get(w, d['defaults'].get(w))
        for iname, (sk, out) in nd['links'].items():
            inp[iname] = [str(ids[sk]), out_index(NODES[sk], out)]
        ct = nd['type']
        if test and ct == 'SaveImage': ct = 'PreviewImage'; inp = {'images': inp['images']}
        api[str(ids[k])] = {'class_type': ct, 'inputs': inp}
    return ids, links, fe, api


def frontend(ids, links, fe):
    nodes = [fe[k] for k in ORDER]
    for i, nd in enumerate(nodes): nd['order'] = i
    groups = []
    for gi, (title, keys, color) in enumerate(GROUPS):
        xs = [fe[k]['pos'][0] for k in keys]; ys = [fe[k]['pos'][1] for k in keys]
        xe = [fe[k]['pos'][0] + fe[k]['size'][0] for k in keys]; ye = [fe[k]['pos'][1] + fe[k]['size'][1] for k in keys]
        groups.append({'id': gi + 1, 'title': title, 'bounding': [min(xs) - 30, min(ys) - 80, max(xe) - min(xs) + 60, max(ye) - min(ys) + 110], 'color': color, 'flags': {}})
    wf = copy.deepcopy(BASE)
    sub = wf['definitions']
    return {'id': '00000000-0000-4000-8000-0a07e2d1c001', 'revision': 0, 'last_node_id': len(nodes), 'last_link_id': len(links),
            'nodes': nodes, 'links': links, 'groups': groups, 'config': {},
            'extra': {'ds': {'scale': 0.3, 'offset': [200, 200]}, 'frontendVersion': BASE['extra'].get('frontendVersion', '1.62.1'), 'VHS_latentpreview': False, 'VHS_latentpreviewrate': 0, 'VHS_MetadataImage': True, 'VHS_KeepIntermediate': True},
            'version': 0.4, 'definitions': sub}
