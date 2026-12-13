from pathlib import Path
import json
import random
import statistics
import subprocess
import sys

import numpy as np
from tokenizers import Tokenizer

cases = Path('cases.txt').read_text().splitlines()
details = json.loads(Path('../run/eval_summary.json').read_text())['final_eval']['details']
tokenizer = Tokenizer.from_file('../run/hf_final/tokenizer.json')
tokenizer.encode_special_tokens = True
probes = {'', '  ', 'Été !', "don't", 'l’été', '123.45', '👍🏽😊', '中文', 'a\tb', 'wait   now', 'foo@example.org'}
for case in cases:
    group, context, raw, target = case.split('|')
    probes.update([context, context+' ', ' '+raw, ' '+target])
for item in details:
    probes.add(item['ctx'].rstrip())
    probes.update(' '+word for word, score in item['scores'])
tests = [(kind, str(bos)+text, [1]*bos + tokenizer.encode(text, add_special_tokens=False).ids)
         for kind, texts in [('ordinary', sorted(probes)), ('NFD', ['cafe\u0301','e\u0301te\u0301']), ('special', ['<s>', '</s>', '<pad>', '<unk>'])]
         for text in texts for bos in (0, 1)]
randomizer = random.Random(907)
orders = [randomizer.sample(cases, len(cases)) for repeat in range(6)]
inputs = sum(orders, [])
models = {'lex':'lex'}
for version, stem, types in [('v1','../baseline-v1/monolith-bilingual-fr-en',['q8_0','q4_k_m']), ('v2','monolith-fr-en-34m-v2',['f16','q8_0','q4_k_m'])]:
    for dtype in types:
        models[version+'-'+dtype] = stem+'-'+dtype+'.gguf'

def run(mode, lines):
    with open(label+'.log','a') as log:
        result = subprocess.run(['./bench',mode,path,sys.argv[1]],input='\n'.join(lines)+'\n',text=True,stdout=subprocess.PIPE,stderr=log,check=True)
    output = result.stdout.splitlines()
    assert len(output) == len(lines)
    return output

for label, path in models.items():
    print(label, flush=True)
    Path(label+'.log').write_text('')
    if label.startswith('v2'):
        tokens = run('tokens',[test[1] for test in tests])
        rows = [(kind,text,expected,list(map(int,line.split()))) for (kind,text,expected),line in zip(tests,tokens)]
        Path(label+'.tokens.json').write_text(json.dumps(rows,ensure_ascii=False))
        for category in ['ordinary','NFD','special']:
            matches = [expected == actual for kind,text,expected,actual in rows if kind == category]
            print(category, sum(matches),len(matches))
            if not matches or not all(matches):
                raise ValueError(f'{label}: tokenizer mismatch for {category}')
    if label != 'lex':
        prompts = [item['ctx']+'|'+'|'.join(word for word, score in item['scores']) for item in details]
        scores = run('scores',prompts)
        Path(label+'.scores.txt').write_text('\n'.join(prompt+'|'+score for prompt,score in zip(prompts,scores))+'\n')
        actual = np.array([list(map(float,row.split())) for row in scores])
        expected = np.array([[score for word,score in item['scores']] for item in details])
        print('rank',sum(actual.argmax(1)==expected.argmax(1)), 'MAE/max vs v2 HF',np.abs(actual-expected).mean(),np.abs(actual-expected).max())
    for mode in ['commit','next']:
        output = run(mode,inputs)
        rows = []
        for index,(case,line) in enumerate(zip(inputs,output)):
            group,context,raw,target = case.split('|')
            ms,valid,*words = line.split('|')
            rows.append(dict(repeat=index//len(cases),group=group,context=context,raw=raw,target=target,valid=int(valid),ms=float(ms),words=words))
        Path(label+'.'+mode+'.jsonl').write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows))
        measured = rows[len(cases):]
        times = [row['ms'] for row in measured]
        print(mode,'mean/p50/p95/p99',np.round([statistics.mean(times),*np.percentile(times,[50,95,99])],3),'>22',sum(time>22 for time in times))
        if mode == 'commit':
            for change in (True,False):
                subset = [row for row in measured if (row['raw']!=row['target']) == change]
                print('fix' if change else 'keep',sum(row['words'][0]==row['target'] for row in subset),len(subset),'valid',sum(row['valid'] for row in subset),'valid errors',sum(row['valid'] and row['words'][0]!=row['target'] for row in subset))
        else:
            print('top3',sum(row['target'] in row['words'][:3] for row in measured),len(measured))
