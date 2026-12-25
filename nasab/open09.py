"""Evidence from file-level syntax and local definitions. No file names or tags."""
import ast,io,re,tokenize
from collections import Counter
from .raw import extract,dice,grams

PREFIX=re.compile(r'(?<![\w.])(?:pip\._vendor|pipenv\.vendor)\.')
def lex(code):
    return tuple(t.string for t in tokenize.generate_tokens(io.StringIO(code).readline)
                 if t.type not in {tokenize.COMMENT,tokenize.INDENT,tokenize.DEDENT,tokenize.NL,
                                   tokenize.NEWLINE,tokenize.ENDMARKER})
def features(code):
    norm=PREFIX.sub('',code)
    tree=ast.parse(norm)
    full=ast.dump(tree)
    # Compare independent representations with and without import rewrites.
    class OmitImports(ast.NodeTransformer):
        def visit_Import(self,node):return None
        def visit_ImportFrom(self,node):return None
    body=ast.dump(OmitImports().visit(tree))
    names={q:v.raw for q,node,v in extract(code)}
    return dict(code=code,tokens=set(grams(lex(code),7)),norm=lex(norm),syntax=full,
                body=body,shingles=set(grams(lex(norm),7)),units=names,
                funcs=set(names.values()))
def comparison(q,v):
    raw=float(q['code']==v['code'])
    a=dice(q['tokens'],v['tokens'])
    b=dice(q['shingles'],v['shingles'])
    syntax=float(q['syntax']==v['syntax'])
    body=float(q['body']==v['body'])
    norm=float(q['norm']==v['norm'])
    overlap=dice(q['funcs'],v['funcs'])
    # Preserve rare differences that set overlap can lose in repetitive files.
    left=Counter(grams(q['norm'],5));right=Counter(grams(v['norm'],5))
    freq=2*sum((left&right).values())/max(1,sum(left.values())+sum(right.values()))
    score=.30*norm+.20*syntax+.15*body+.20*freq+.10*b+.05*overlap
    return dict(bytes=raw,token=a,canon=norm,ast=syntax,funcs=overlap,normalized=b,
                frequency=freq,nasab=score)
def distance_ratio(first,second):
    if first==second:return 0.
    return 1-(1-first)/max(1-second,1e-12)
def file_policies(q,bank):
    comp={k:comparison(q,v) for k,v in bank.items()}
    outputs={}
    for m in next(iter(comp.values())):
        scores={k:v[m] for k,v in comp.items()}
        order=sorted(scores,key=lambda k:(-scores[k],k))
        best,second=scores[order[0]],scores[order[1]]
        tied=[k for k in order if scores[k]==best]
        if m in ('bytes','ast','canon'):
            outputs[m]=(best,tied[:3] if best else [])
        elif m=='nasab':
            # Abstain if even top-score ties exceed the review budget.
            outputs[m]=(best,tied if len(tied)<=3 else [])
        else:
            outputs[m]=(best,order[:3])
        if m=='normalized':
            outputs['ratio']=(distance_ratio(best,second),order[:3])
            outputs['margin']=(best-second,order[:3])
    return outputs
def proposals(q,bank):
    return {m:{name:(score,[(k,name) for k in order if name in bank[k]['units']])
               for name in q['units']} for m,(score,order) in file_policies(q,bank).items()}
