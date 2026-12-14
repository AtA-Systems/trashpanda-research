"""Synchronous controller storage. Only STORE requests go to stdout."""
import base64
import hashlib
import io
import json
import sys

import torch


def _request(**request):
    print('STORE ' + json.dumps(request, separators=(',', ':')), flush=True)
    line = sys.stdin.readline()
    if not line.endswith('\n'):
        raise EOFError('Missing or truncated storage response')
    reply = json.loads(line)
    if not isinstance(reply, dict) or reply.get('ok') is not True:
        raise ValueError('Storage request failed: ' + request['component'])
    return reply


def put(component, generation, data):
    sha = hashlib.sha256(data).hexdigest()
    reply = _request(op='put', component=component, generation=generation, sha256=sha,
                     data=base64.b64encode(data).decode('ascii'))
    if reply != {'ok': True, 'sha256': sha}:
        raise ValueError('Invalid storage acknowledgement: ' + component)
    return sha


def get(component):
    reply = _request(op='get', component=component)
    if reply == {'ok': True, 'data': None}:
        return None
    if set(reply) != {'ok', 'data', 'sha256'} or not isinstance(reply['data'], str):
        raise ValueError('Invalid storage response: ' + component)
    data = base64.b64decode(reply['data'], validate=True)
    if hashlib.sha256(data).hexdigest() != reply['sha256']:
        raise ValueError('Storage digest differs: ' + component)
    return data


def put_json(component, value):
    data = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return put(component, 1, data)


def put_state(component, generation, state):
    buffer = io.BytesIO()
    torch.save(state, buffer)
    return put(component, generation, buffer.getvalue())


def get_state(component, spec, plan_id):
    data = get(component)
    if data is None:
        return None
    state = torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
    if state['plan'] != plan_id or state['spec'] != spec:
        raise ValueError('Recovery plan/component differs')
    return state
