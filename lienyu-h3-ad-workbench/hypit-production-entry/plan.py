"""Recompute the production-entry shot selection from the editable component template."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
TEMPLATE = HERE.parent / 'hypit-component-pilot/template.json'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan(template, selection):
    entity, attribute = selection['entity'], selection['attribute']
    if attribute not in template['entities'][entity]['editable_attributes']:
        raise ValueError('attribute is not editable on the selected entity')
    shot = selection['shot']
    if shot not in {s['id'] for s in template['shots']}:
        raise ValueError('unknown shot')
    result = []
    for item in template['shots']:
        visible = entity in item.get('entities', []) and item.get('attribute') == attribute
        if item['id'] == shot and not visible:
            raise ValueError('the selected attribute is not visible in the requested shot')
        source = (TEMPLATE.parent / (item['fixed_source'] if 'fixed_source' in item else item['sources']['red'])).resolve()
        result.append({'shot':item['id'], 'impact':visible and item['id'] == shot,
                       'source_sha256':digest(source), 'source':str(source.relative_to(ROOT))})
    return result


if __name__ == '__main__':
    req = json.loads((HERE / 'request.json').read_text())
    if req['template_sha256'] != digest(TEMPLATE):
        raise ValueError('template changed')
    template = json.loads(TEMPLATE.read_text())
    matches = plan(template,req['selection'])
    if matches != req['shots']:
        raise ValueError('registered input differs from current template bindings')
    result = [s['shot'] for s in matches if s['impact']]
    if result != req['expected_impacted']:
        raise ValueError('plan differs from manually declared ground truth')
    print(json.dumps({'affected':result, 'reused':[s['shot'] for s in matches if not s['impact']]}))
