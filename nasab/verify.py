"""Read an offline planning problem, print one recommendation, perform no action."""
import argparse
import json
import sys

from ._json import check_fields, read_answers, read_object
from .review import compile_actions
from .fast_review import SplitPlanner


def suggest(obj):
    check_fields(obj, {'carriers', 'blocks', 'tables', 'remaining'}, {'weights', 'answers'})
    acts = compile_actions(obj['carriers'], obj['blocks'])
    p = SplitPlanner(acts, obj['tables'], obj.get('weights'))
    decision = p.recommend(read_answers(obj.get('answers', {})), obj['remaining'])
    for k, d in list(decision.items()):
        if k.startswith('drop_'):
            decision[k] = [i for i in range(d.bit_length()) if d >> i & 1]
    return decision


def main(argv=None, stdin=None, stdout=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    try:
        decision = suggest(read_object(sys.stdin if stdin is None else stdin))
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(decision, indent=2, allow_nan=False), file=sys.stdout if stdout is None else stdout)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
