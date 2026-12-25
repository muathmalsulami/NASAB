import sys,json,argparse
from . import Problem
from .report import report
parser=argparse.ArgumentParser(description='Fixed panel, authorized JSON evidence from stdin only')
parser.add_argument('--nodes',type=int)
parser.add_argument('--backend',choices=('python','highs','cp','ordered','frontier','budget','equal'),default='python')
parser.add_argument('--exact-cost',type=int)
parser.add_argument('--max-cost',type=int)
parser.add_argument('--seconds',type=float)
parser.add_argument('--primary-only',action='store_true')
parser.add_argument('--nominal-cap',type=int)
parser.add_argument('--mode',choices=('credit','basic'))
args=parser.parse_args()
def unique(pairs):
    if len(dict(pairs))!=len(pairs):
        raise ValueError('duplicate JSON field')
    return dict(pairs)
try:
    data=json.load(sys.stdin,object_pairs_hook=unique)
    if (args.backend=='budget') != (args.max_cost is not None):
        parser.error('use --backend budget and --max-cost together')
    if (args.backend=='equal') != (args.exact_cost is not None):
        parser.error('use --backend equal and --exact-cost together')
    if args.backend in ('ordered','frontier','budget','equal'):
        if args.primary_only or args.mode is not None or args.nodes is not None:
            parser.error('specialized DP accepts --seconds and --nominal-cap')
        opts=dict(seconds=5 if args.seconds is None else args.seconds)
        if args.backend=='budget':
            opts['max_cost']=args.max_cost
        if args.backend=='equal':
            opts['exact_cost']=args.exact_cost
    elif args.backend=='python':
        if args.primary_only:
            parser.error('--primary-only requires highs or cp')
        opts=dict(nodes=100000 if args.nodes is None else args.nodes,mode=args.mode or 'credit',seconds=args.seconds)
    else:
        if args.nodes is not None or args.mode is not None:
            parser.error('--mode and --nodes apply to python only')
        opts=dict(seconds=5 if args.seconds is None else args.seconds,primary_only=args.primary_only)
    result=report(Problem(**data),backend=args.backend,nominal_cap=args.nominal_cap,**opts)
except (ValueError,TypeError,AttributeError,ImportError) as exc:
    parser.error(str(exc))
print(json.dumps(result,sort_keys=True))



