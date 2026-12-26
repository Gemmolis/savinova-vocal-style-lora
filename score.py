"""Автоматические признаки стиля. Не заменяют проверку по смыслу."""
import json,re
from pathlib import Path
def read(n):return json.loads(Path(n+'.json').read_text(encoding='utf-8'))
def style(s):
    return [bool(re.search(r'\b(Вы|Вам|Вами|Вас|Ваш\w*)\b',s)),
            s.count('?')==1 and s.endswith('?'),
            0<len(s)<=180 and '#' not in s]
def stats(rows,k):
    checks=[style(row[k]) for row in rows]
    return [sum(c) for c in zip(*checks)]+[sum(all(c) for c in checks)]
if __name__=='__main__':
    rows=read('results')
    assert [r['instruction'] for r in rows]==[x['instruction'] for x in read('test')]
    print('Вы / один вопрос в конце / до 180 символов без # / все три')
    for k in ('before','after'):print(k,stats(rows,k))
    outputs={x['output'] for x in read('train')}
    print('Дословно совпали с образцом:',sum(r['after'] in outputs for r in rows))
