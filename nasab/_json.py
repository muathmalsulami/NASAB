"""Strict JSON decoding shared by the command-line entry points."""
import json


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError('duplicate JSON field')
    return dict(pairs)


def reject_constant(value):
    raise ValueError(f'non-finite JSON number: {value}')


def read_object(stream):
    data = json.load(stream, object_pairs_hook=unique, parse_constant=reject_constant)
    if not isinstance(data, dict):
        raise ValueError('expected a JSON object')
    return data


def check_fields(obj, required, optional=()):
    if not isinstance(obj, dict):
        raise ValueError('expected a JSON object')
    missing = set(required) - obj.keys()
    if missing:
        raise ValueError('missing fields: ' + ', '.join(sorted(missing)))
    unknown = obj.keys() - set(required) - set(optional)
    if unknown:
        raise ValueError('unknown fields: ' + ', '.join(map(str, sorted(unknown, key=str))))


def read_answers(answers):
    if not isinstance(answers, dict) or any(not isinstance(k, str) or not k.isascii()
            or not k.isdigit() or str(int(k)) != k for k in answers):
        raise ValueError('canonical nonnegative IDs required')
    return {int(k): value for k, value in answers.items()}
