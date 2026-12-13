import json
import os
import struct
import hashlib
import re
import folder_paths

# Metadata for LoRA Manager rows. A direct row can be inspected without loading its model.
_MANAGER = 'Lora Loader (LoraManager)'
_DECLARED = ('trigger_words', 'trigger_word', 'triggerWords', 'activation text', 'activation_text',
             'activationText', 'modelspec.trigger_word', 'modelspec.trigger_phrase', 'trainedWords')
_EXTS = ('.safetensors', '.ckpt', '.pt', '.bin')

def _source(prompt, unique_id):
    inputs = (prompt or {}).get(str(unique_id), {}).get('inputs', {})
    link = inputs.get('loaded_loras')
    if isinstance(link, (list, tuple)) and len(link) == 2:
        return (prompt or {}).get(str(link[0]), {})
    return {}

def _rows(source):
    if source.get('class_type') != _MANAGER:
        return None
    inputs = source['inputs']
    rows = inputs.get('loras')
    if isinstance(rows, dict):
        rows = rows.get('__value__')
    if inputs.get('lora_stack') or not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        return None
    return [row['name'] for row in rows if row.get('active') and row.get('name')]

def _words(value):
    if isinstance(value, str):
        value = value.strip()
        if value.startswith('['):
            try:
                value = json.loads(value)
            except ValueError:
                pass
        if isinstance(value, str):
            value = value.split(',')
    if not isinstance(value, list):
        return []
    return [word.strip() for word in value if isinstance(word, str) and word.strip()]

def _locate(name):
    name = name.replace('\\', '/')
    if os.path.isabs(name) or '..' in name.split('/'):
        return None
    filenames = (name,) if name.lower().endswith(_EXTS) else tuple(name + ext for ext in _EXTS)
    for filename in filenames:
        path = folder_paths.get_full_path('loras', filename)
        if path:
            return path
    targets = {os.path.basename(item) for item in filenames}
    found = [p for p in folder_paths.get_filename_list('loras') if os.path.basename(p) in targets]
    if len(found) == 1:
        return folder_paths.get_full_path('loras', found[0])
    return None

def _manager_report(names, max_tags, manual_fallback):
    from pathlib import Path
    manual = {}
    for line in manual_fallback.splitlines():
        name, sep, value = line.partition('=')
        if sep:
            manual[name.strip().casefold()] = _words(value)
    all_words, seen_words, lines = [], set(), []
    for name in dict.fromkeys(names):
        path = _locate(name)
        if not path:
            lines.append(f'{name}: file missing or ambiguous')
            continue
        p = Path(path)
        lines.append(name)
        def record(label, words):
            if words:
                lines.append('  ' + label + ': ' + ', '.join(words))
                for word in words:
                    if word.casefold() not in seen_words:
                        all_words.append(word)
                        seen_words.add(word.casefold())
            return bool(words)
        meta = {}
        if p.suffix.lower() == '.safetensors':
            try:
                with p.open('rb') as stream:
                    size, = struct.unpack('<Q', stream.read(8))
                    if size > 100_000_000:
                        raise ValueError('metadata header too large')
                    meta = json.loads(stream.read(size)).get('__metadata__') or {}
            except (OSError, ValueError, TypeError, struct.error):
                lines.append('  Could not read embedded metadata.')
        declared = False
        def fields(obj, label):
            found = False
            if isinstance(obj, dict):
                for key in _DECLARED:
                    found |= record(f'{label} / {key}', _words(obj.get(key)))
            return found
        declared |= fields(meta, 'embedded')
        for side in dict.fromkeys([p.with_suffix('.metadata.json'), p.with_suffix('.civitai.info'),
                                   Path(str(p) + '.civitai.info'), p.with_suffix('.json'),
                                   p.with_suffix('.rgthree-info.json'), Path(str(p) + '.rgthree-info.json')]):
            if not side.is_file():
                continue
            try:
                data = json.loads(side.read_bytes())
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            declared |= fields(data, side.name)
            declared |= fields(data.get('civitai'), side.name + ' / civitai')
        if not declared:
            declared = record('manual fallback', manual.get(name.casefold()) or manual.get(p.name.casefold(), []))
        if not declared:
            lines.append('  No recorded trigger words.')
        if max_tags:
            try:
                freq = meta.get('ss_tag_frequency', {})
                if isinstance(freq, str):
                    freq = json.loads(freq)
                totals = {}
                for group in freq.values() if isinstance(freq, dict) else ():
                    for tag, count in group.items() if isinstance(group, dict) else ():
                        if isinstance(tag, str) and isinstance(count, (int, float)):
                            totals[tag] = totals.get(tag, 0) + count
                ranked = sorted(totals, key=totals.get, reverse=True)[:max_tags]
                if ranked:
                    lines.append('  Frequent training tags (candidates only): ' + ', '.join(ranked))
            except (ValueError, TypeError):
                pass
    return ', '.join(all_words), '\n'.join(lines) or 'No active LoRAs.'

class SparkLoraMetadataTags:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'enabled': ('BOOLEAN', {'default': True}), 'lora_node_ids': ('STRING', {'default': '67,79,80,81,82,83,84,85,86,87,88,89,90'}), 'max_tags_per_lora': ('INT', {'default': 3, 'min': 0, 'max': 30}), 'manual_fallback': ('STRING', {'default': 'j4st1n-krea-2-base-2026-11-22-epoch-20.safetensors=j4st1n', 'multiline': True})}, 'optional': {'loaded_loras': ('STRING', {'forceInput': True, 'lazy': True})}, 'hidden': {'prompt': 'PROMPT', 'unique_id': 'UNIQUE_ID'}}
    RETURN_TYPES = ('STRING', 'STRING')
    RETURN_NAMES = ('tags', 'report')
    FUNCTION = 'collect'
    CATEGORY = 'Spark/LoRA'
    @classmethod
    def IS_CHANGED(cls, enabled, lora_node_ids, max_tags_per_lora, manual_fallback, prompt=None, loaded_loras=None, unique_id=None):
        if _source(prompt, unique_id) or loaded_loras is not None:
            return float("nan")
        return hashlib.sha256(json.dumps(prompt, sort_keys=True, default=str).encode()).hexdigest()
    def check_lazy_status(self, enabled=True, prompt=None, unique_id=None, loaded_loras=None, **kwargs):
        source = _source(prompt, unique_id)
        if enabled and source and _rows(source) is None and loaded_loras is None:
            return ["loaded_loras"]
        return []

    def collect(self, enabled, lora_node_ids, max_tags_per_lora, manual_fallback, prompt=None, loaded_loras=None, unique_id=None):
        if not enabled: return ('', 'LoRA switch is off.')
        source = _source(prompt, unique_id)
        if source or loaded_loras is not None:
            names = _rows(source)
            if names is None:
                names = re.findall(r"<lora:([^:>]+):[^>]+>", loaded_loras or "", re.IGNORECASE)
            return _manager_report(names, max_tags_per_lora, manual_fallback)
        prompt = prompt or {}
        fallback = {}
        for line in manual_fallback.splitlines():
            if '=' in line:
                name, tags = line.split('=', 1); fallback[name.strip().casefold()] = [x.strip() for x in tags.split(',') if x.strip()]
        tags, seen_tags, seen_files, report = [], set(), set(), []
        for node_id in (x.strip() for x in lora_node_ids.split(',')):
            node = prompt.get(node_id)
            if not node or node.get('class_type') not in ('LoraLoader', 'LoraLoaderModelOnly'): continue
            inputs = node.get('inputs', {})
            name, strength = inputs.get('lora_name'), inputs.get('strength_model', 0)
            if not isinstance(name, str) or not isinstance(strength, (float, int)):
                report.append(f'Node {node_id}: connected name/strength not supported; use direct widgets.'); continue
            if not strength or name.casefold() in seen_files: continue
            seen_files.add(name.casefold())
            try:
                path = folder_paths.get_full_path('loras', name)
                if not path: raise ValueError('file not found')
                with open(path, 'rb') as f:
                    size = struct.unpack('<Q', f.read(8))[0]
                    if size > 100_000_000: raise ValueError('metadata header too large')
                    meta = json.loads(f.read(size)).get('__metadata__', {})
                chosen = fallback.get(name.casefold()) or fallback.get(os.path.basename(name).casefold())
                source = 'manual fallback' if chosen else ''
                if not chosen:
                    for key in ('trigger_words', 'trigger_word', 'activation text', 'activation_text', 'modelspec.trigger_word'):
                        value = meta.get(key)
                        if isinstance(value, str) and value.strip():
                            try: parsed = json.loads(value)
                            except (ValueError, TypeError): parsed = value
                            if isinstance(parsed, list): chosen = [str(x).strip() for x in parsed if str(x).strip()]
                            elif isinstance(parsed, str): chosen = [x.strip() for x in parsed.split(',') if x.strip()]
                            if chosen: source = key; break
                if not chosen:
                    stem = os.path.splitext(path)[0]
                    for sidecar in (stem + '.json', path + '.civitai.info', path + '.rgthree-info.json'):
                        if not os.path.isfile(sidecar):
                            continue
                        try:
                            with open(sidecar, 'r', encoding='utf-8') as sf:
                                data = json.load(sf)
                        except (OSError, ValueError, UnicodeError):
                            continue
                        if not isinstance(data, dict):
                            continue
                        for key in ('activation text', 'activation_text', 'trigger_words', 'trigger_word', 'trainedWords'):
                            value = data.get(key)
                            if isinstance(value, str):
                                chosen = [x.strip() for x in value.split(',') if x.strip()]
                            elif isinstance(value, list):
                                chosen = [str(x).strip() for x in value if isinstance(x, str) and x.strip()]
                            if chosen:
                                source = 'sidecar ' + os.path.basename(sidecar)
                                break
                        if chosen:
                            break
                if not chosen and max_tags_per_lora:
                    freq = meta.get('ss_tag_frequency', '{}')
                    freq = json.loads(freq) if isinstance(freq, str) else freq
                    totals = {}
                    for dataset in freq.values() if isinstance(freq, dict) else []:
                        if isinstance(dataset, dict):
                            for tag, count in dataset.items():
                                if isinstance(count, (int, float)) and isinstance(tag, str) and tag.strip(): totals[tag.strip()] = totals.get(tag.strip(), 0) + count
                    chosen = [x for x, _ in sorted(totals.items(), key=lambda x: -x[1])[:max_tags_per_lora]]
                    source = 'frequent training tags (may not be trigger words)'
                chosen = chosen or []
                for tag in chosen:
                    key = tag.casefold()
                    if key not in seen_tags: seen_tags.add(key); tags.append(tag)
                report.append(f'{name}: {source or "no tags found"} — {", ".join(chosen) if chosen else "add filename=trigger in manual_fallback"}')
            except (OSError, ValueError, TypeError, json.JSONDecodeError, struct.error) as e:
                report.append(f'{name}: metadata unavailable ({type(e).__name__})')
        return (', '.join(tags), '\n'.join(report) or 'No active LoRAs found.')

NODE_CLASS_MAPPINGS = {'SparkLoraMetadataTags': SparkLoraMetadataTags}
NODE_DISPLAY_NAME_MAPPINGS = {'SparkLoraMetadataTags': 'LoRA metadata tags (Spark)'}
