"""Offline comparison of archived C0 fixtures. Run from the repository root."""
import random, hashlib, json, os, platform, subprocess, tarfile, tempfile
from pathlib import Path
from collections import Counter

root = Path(__file__).resolve().parent
checkout = Path.cwd()
benchmark = checkout/'training/runs/monolith-fr-en-34m-v2/benchmark'
current = '08f17c06bb3039932af2bc89f24f6bbefefab511'
versions = ['dea6a0badf38c8cf329e8336e517bc120068171e',
            '6502980a41b52b3a8b29cb4875aa3d1cf87a9565',
            'c2277ea91c8cf31e0bab42d016af9903491a677c', current]
lex = 'android/app/src/main/assets/monolith_lexicon.bin'
def verified(data, sha):
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f'Expected {sha}')
    return data

verified(Path(lex).read_bytes(), '8e2d41942c93a19f58bc2d1613bef543fbf31c1349f8104a5f7ddda7f33dc1b3')
source = (benchmark/'cases.txt').read_text(encoding='utf-8').splitlines()
rng = random.Random(907)
fixtures = ''.join(case+'\n' for _ in range(6) for case in rng.sample(source,len(source)))
cases = verified(fixtures.encode(), '14b9dad205438b028b514950eb33acdb400fbb7b1859bcbc9ef7a6ecf956f8d2')
record = verified((benchmark/'c0/razr/evidence/bench-1.txt').read_bytes(), '786cdf12c1680e3b876ab32de06f6defe0a9ffa4e5cb39dfea7b42ba41c44d5e')
phone = [line.split() for line in record.decode().splitlines() if line.startswith('commit ')]
with tarfile.open(checkout/'training/runs/monolith-fr-en-34m-v2/benchmark/c0/spark-evidence.tar.gz') as archive:
    lines = verified(archive.extractfile('lex.commit.jsonl').read(), 'fae97f2ffec2fc90f10feec897ef2a420c53e03be80422ae26c0df8078d4df65')
spark = [json.loads(line) for line in lines.splitlines()]
if len(spark) != 360:
    raise ValueError('Incomplete data')
hits = []
changes = Counter()
for i, (row, fixture, receipt) in enumerate(zip(spark, cases.decode().splitlines(), phone, strict=True)):
    if (fixture.split('|') != [row[k] for k in ('group','context','raw','target')] or
        int(receipt[1]) != i or row['repeat'] != i//60 or
        receipt[3] != str(row['raw']==row['target']).lower() or receipt[4] not in ('true','false')):
        raise ValueError(f'Misalignment at {i}')
    hits.append(receipt[4]=='true')
    if i>=60 and hits[-1] != (row['words'][0]==row['target']):
        changes[(row['raw'],row['target'],row['words'][0],receipt[4])] += 1
print('raw, target, Spark commit, Razr hit, measured count')
for fields,n in changes.items():
    print(*fields,n)
compiler = os.environ.get('CXX','g++')
print(platform.machine(),subprocess.check_output([compiler,'--version'],text=True).splitlines()[0])
print('Revision display Razr-hit agreement Spark-words agreement keep/150 fix/150 measured Razr differences')
for rev in versions:
    with tempfile.TemporaryDirectory() as work:
        sources = []
        for stem in ('autocorrect_engine','lexicon','llama_reranker','spatial_model'):
            for ext in ('.h','.cpp'):
                name = stem+ext
                path = Path(work)/name
                path.write_bytes(subprocess.check_output(['git','-C',checkout,'show',f'{rev}:engine/src/{name}']))
                if ext=='.cpp':
                    sources.append(path)
        binary = Path(work)/'replay'
        subprocess.run([compiler,'-std=c++17','-O3','-I',work,root/'replay.cpp',*sources,'-o',binary],
                       check=True,env={**os.environ,'TMPDIR':work})
        for d in ('0','1'):
            output = subprocess.check_output([binary,lex,d],input=cases).decode().splitlines()
            same = words = keep = fix = 0
            diff = Counter()
            for i,(line,row,hit) in enumerate(zip(output,spark,hits,strict=True)):
                result = line.split('|')
                ok = result[0]==row['target']
                same += ok==hit
                words += result==row['words']
                if i>=60:
                    if ok!=hit:
                        diff[row['raw']] += 1
                    if row['raw']==row['target']:
                        keep += ok
                    else:
                        fix += ok
            print(rev[:7],d,same,words,keep,fix,dict(diff),flush=True)
