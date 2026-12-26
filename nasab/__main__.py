"""Run the interval-panel optimizer on a JSON object from standard input."""
import argparse
import json
import sys

from . import Problem
from .report import report


from ._json import read_object, unique

def main(argv=None, stdin=None, stdout=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nodes', type=int, help='Python search node limit')
    parser.add_argument('--backend', choices=('python', 'highs', 'cp', 'ordered', 'frontier', 'budget', 'equal'), default='python')
    parser.add_argument('--exact-cost', type=int, help='required removal cost for equal backend')
    parser.add_argument('--max-cost', type=int, help='maximum removal cost for budget backend')
    parser.add_argument('--seconds', type=float, help='search time limit in seconds')
    parser.add_argument('--primary-only', action='store_true', help='solve only the worst-world objective (highs/cp)')
    parser.add_argument('--nominal-cap', type=int, help='cap on remaining coverage in first world')
    parser.add_argument('--mode', choices=('credit', 'basic'), help='Python lower-bound strategy')
    args = parser.parse_args(argv)
    if (args.backend == 'budget') != (args.max_cost is not None):
        parser.error('use --backend budget and --max-cost together')
    if (args.backend == 'equal') != (args.exact_cost is not None):
        parser.error('use --backend equal and --exact-cost together')
    if args.backend in ('ordered', 'frontier', 'budget', 'equal'):
        if args.primary_only or args.mode is not None or args.nodes is not None:
            parser.error('specialized DP accepts --seconds and --nominal-cap')
        opts = dict(seconds=5 if args.seconds is None else args.seconds)
        if args.backend == 'budget':
            opts['max_cost'] = args.max_cost
        if args.backend == 'equal':
            opts['exact_cost'] = args.exact_cost
    elif args.backend == 'python':
        if args.primary_only:
            parser.error('--primary-only requires highs or cp')
        opts = dict(nodes=100000 if args.nodes is None else args.nodes,
                    mode=args.mode or 'credit', seconds=args.seconds)
    else:
        if args.nodes is not None or args.mode is not None:
            parser.error('--mode and --nodes apply to python only')
        opts = dict(seconds=5 if args.seconds is None else args.seconds,
                    primary_only=args.primary_only)
    try:
        data = read_object(sys.stdin if stdin is None else stdin)
        result = report(Problem(**data), backend=args.backend, nominal_cap=args.nominal_cap, **opts)
    except (ValueError, TypeError, ImportError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, sort_keys=True, allow_nan=False), file=sys.stdout if stdout is None else stdout)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
