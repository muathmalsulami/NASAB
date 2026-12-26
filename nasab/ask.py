"""Score a small Bayesian review panel from JSON standard input; no external data."""
import argparse
import json
import sys

from .lineage import Lineage
from ._json import check_fields, read_answers, read_object, unique


def recommend(obj):
    check_fields(obj, {'probs', 'groups', 'rho', 'quota'}, {'answers', 'remaining'})
    answers = read_answers(obj.get('answers', {}))
    p = Lineage(obj['probs'], obj['groups'], obj['rho'], obj['quota'])
    return p.suggest(answers,
                     obj.get('remaining', min(p.n, 3) - len(answers)))


def main(argv=None, stdin=None, stdout=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    try:
        obj = read_object(sys.stdin if stdin is None else stdin)
        result = recommend(obj)
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False), file=sys.stdout if stdout is None else stdout)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
