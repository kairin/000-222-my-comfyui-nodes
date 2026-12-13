import json
import math

import numpy as np
from scipy.optimize import linear_sum_assignment


def parse_proposals(text, source):
    data = json.loads(text)
    if not isinstance(data, dict) or not isinstance(data.get('people'), list):
        raise ValueError(f'{source}: expected an object with a people list.')
    if len(data['people']) > 100:
        raise ValueError(f'{source}: at most 100 people can be compared at once.')
    ids = set()
    for person in data['people']:
        if not isinstance(person, dict) or not isinstance(person.get('id'), str) or not person['id'].strip():
            raise ValueError(f'{source}: each person needs a non-empty id.')
        if person['id'] in ids:
            raise ValueError(f'{source}: person IDs must be unique.')
        ids.add(person['id'])
        box = person.get('box')
        if (not isinstance(box, list) or len(box) != 4 or
                not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and 0 <= x <= 1 for x in box) or
                box[0] >= box[2] or box[1] >= box[3]):
            raise ValueError(f'{source}: {person["id"]} needs a normalized [left, top, right, bottom] box.')
        attrs = person.get('attributes', {})
        if not isinstance(attrs, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in attrs.items()):
            raise ValueError(f'{source}: attributes must be text key/value pairs.')
    return data


def overlap(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, right-left) * max(0, bottom-top)
    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])
    return intersection / (area_a + area_b - intersection)


def compare(left, right, threshold, decisions):
    if left.get('image_id') and right.get('image_id') and left['image_id'] != right['image_id']:
        raise ValueError('The two proposal sets refer to different image IDs.')
    a, b = left['people'], right['people']
    weights = np.array([[overlap(x['box'], y['box']) for y in b] for x in a], dtype=float).reshape(len(a), len(b))
    pairs = []
    if a and b:
        # Valid matches are favored first, then overlap breaks ties.
        rewards = np.where(weights >= threshold, 101 + weights, 0)
        ai, bi = linear_sum_assignment(rewards, maximize=True)
        pairs = [(int(i), int(j)) for i, j in zip(ai, bi) if weights[i, j] >= threshold]
    matched_a = {i for i, _ in pairs}
    matched_b = {j for _, j in pairs}
    entries = [(a[i], b[j], float(weights[i, j])) for i, j in pairs]
    entries += [(person, None, None) for i, person in enumerate(a) if i not in matched_a]
    entries += [(None, person, None) for j, person in enumerate(b) if j not in matched_b]
    report = []
    unknown = {'', 'unknown', 'uncertain', 'unconfirmed', 'not visible', 'not stated'}
    for first, second, iou in entries:
        left_id = first['id'] if first else None
        right_id = second['id'] if second else None
        key = json.dumps([left_id, right_id], ensure_ascii=False, separators=(',', ':'))
        attrs = {}
        left_attrs = first.get('attributes', {}) if first else {}
        right_attrs = second.get('attributes', {}) if second else {}
        for name in sorted(left_attrs.keys() | right_attrs.keys()):
            l, r = left_attrs.get(name, ''), right_attrs.get(name, '')
            if l.strip().casefold() in unknown or r.strip().casefold() in unknown:
                result = 'uncertain'
            else:
                result = 'agree' if l.strip().casefold() == r.strip().casefold() else 'disagree'
            attrs[name] = {'assistant': l or None, 'model': r or None, 'comparison': result}
        review = decisions.get(key)
        if review is not None and (not isinstance(review, dict) or not isinstance(review.get('final_attributes'), dict)):
            raise ValueError(f'Review for {key} must contain final_attributes as an object.')
        report.append({'review_key': key, 'assistant': first, 'model': second,
                       'box_overlap_iou': round(iou, 4) if iou is not None else None,
                       'matching': 'matched' if first and second else 'unmatched',
                       'attributes': attrs, 'review_status': 'reviewed' if review is not None else 'needs_review',
                       'reviewed_decision': review})
    unused = set(decisions) - {row['review_key'] for row in report}
    if unused:
        raise ValueError('Review keys do not match the current proposals: ' + ', '.join(sorted(unused)))
    return {'image_id': left.get('image_id') or right.get('image_id'), 'matches': report,
            'notice': 'Agreement is not proof. Check each box and label on the image before marking it reviewed.'}


class SubjectReviewCompare:
    @classmethod
    def INPUT_TYPES(cls):
        example = '{"image_id":"example","people":[{"id":"person-1","box":[0.1,0.1,0.4,0.9],"attributes":{"appearance":"unknown"}}]}'
        return {'required': {
            'assistant_proposals': ('STRING', {'default': example, 'multiline': True}),
            'model_proposals': ('STRING', {'default': example, 'multiline': True}),
            'minimum_overlap': ('FLOAT', {'default': 0.3, 'min': 0.05, 'max': 1.0, 'step': 0.05}),
            'reviewed_decisions': ('STRING', {'default': '[]', 'multiline': True,
                'tooltip': 'List explicit reviews with assistant_id, model_id, and final_attributes.'}),
        }}

    RETURN_TYPES = ('STRING',)
    RETURN_NAMES = ('comparison_json',)
    FUNCTION = 'run'
    CATEGORY = 'image/subject review'
    OUTPUT_NODE = True

    def run(self, assistant_proposals, model_proposals, minimum_overlap, reviewed_decisions):
        a = parse_proposals(assistant_proposals, 'Assistant')
        b = parse_proposals(model_proposals, 'Model')
        decisions = json.loads(reviewed_decisions or '[]')
        if isinstance(decisions, list):
            indexed = {}
            for review in decisions:
                if not isinstance(review, dict) or 'assistant_id' not in review or 'model_id' not in review:
                    raise ValueError('Each review needs assistant_id, model_id, and final_attributes.')
                key = json.dumps([review['assistant_id'], review['model_id']], ensure_ascii=False, separators=(',', ':'))
                if key in indexed:
                    raise ValueError('A person pair can only have one reviewed decision.')
                indexed[key] = review
            decisions = indexed
        if not isinstance(decisions, dict):
            raise ValueError('Reviewed decisions must be a JSON list or object.')
        result = compare(a, b, minimum_overlap, decisions)
        summary = json.dumps(result, ensure_ascii=False, indent=2)
        return {'ui': {'text': [summary]}, 'result': (summary,)}


NODE_CLASS_MAPPINGS = {'SubjectReviewCompare': SubjectReviewCompare}
NODE_DISPLAY_NAME_MAPPINGS = {'SubjectReviewCompare': 'Compare Subject Proposals'}
