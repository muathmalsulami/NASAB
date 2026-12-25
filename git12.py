"""Fetch pinned repository objects into isolated bare caches. Never check out or import."""
from fetch09 import Path,sha,sys,save,load,cf,re
import subprocess,os
def git(p,*args,timeout=60):
    return subprocess.run(['git','-c','core.hooksPath=NUL','-c','gc.auto=0','-C',str(p),*args],
        env={**os.environ,'GIT_TERMINAL_PROMPT':'0','GCM_INTERACTIVE':'never','GIT_NO_LAZY_FETCH':'1'},
        check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=timeout).stdout
def fetch(n,root,rev):
    if not re.fullmatch(r'[\w.-]+/[\w.-]+',n) or not re.fullmatch('HEAD|[0-9a-f]{40}',rev):raise ValueError(n)
    p=root/sha(n.encode())[:16]
    if p.is_symlink():raise ValueError(p)
    p.mkdir(exist_ok=True,parents=True)
    if not (p/'HEAD').exists():git(p,'init','--bare','--quiet')
    if not (p/'pinned').exists():
        git(p,'fetch','--quiet','--no-tags','--depth=160','https://github.com/'+n+'.git',rev,timeout=100)
        head=git(p,'rev-parse','FETCH_HEAD').decode().strip()
        (p/'pinned').write_text(head)
    head=(p/'pinned').read_text()
    if rev!='HEAD' and head!=rev:raise ValueError('wrong revision')
    return head

if __name__=='__main__':
    base=Path(sys.argv[1])
    record='--record' in sys.argv
    d={n:'HEAD' for n in Path('repos12.txt').read_text(encoding='utf-8-sig').split()} if record else load('pins12.json')
    def work(n):
        try:return n,fetch(n,base,d[n])
        except (subprocess.SubprocessError,OSError) as err:
            if not record:raise
            print('failed',n,str(getattr(err,'stderr',''))[:120],flush=True)
            return n,None
    with cf.ThreadPoolExecutor(5) as pool:
        pins={k:v for k,v in pool.map(work,d) if v}
    if record:save('pins12.json',pins)
    print('pins',len(pins))
