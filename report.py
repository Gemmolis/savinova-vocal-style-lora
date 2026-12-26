from html import escape as h
from score import *
rows=read('results')
loss=read('loss')
b=stats(rows,'before'); a=stats(rows,'after')
repeat=sum(r['after'] in {s['output'] for s in read('train')} for r in rows)
def example(i):
    r=rows[i]
    return f"""<article><label>{i+1:02d} / {h(r['topic'])}</label><h3>{h(r['instruction'])}</h3>
    <div class="grid"><div><small>До обучения</small><p>{h(r['before'].split('#')[0].strip())}</p></div><div class="new"><small>После LoRA</small><p>{h(r['after'].split('#')[0].strip())}</p></div></div></article>"""
def table():
    return ''.join(f'<tr><td>{s}</td><td>{x}/12</td><td>{y}/12</td></tr>' for s,x,y in zip(['Обращение на «Вы»','Один вопрос в конце','До 180 знаков без #','Все три признака'],b,a))
def group(ix):
    return ''.join(example(i) for i in ix)
headline,problem,analysis=json.loads(Path('review.json').read_text(encoding='utf8'))
Path('case-vocal-style.html').write_text(f"""<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Дообучение стиля общения · Анастасия Савинова</title>
<style>
*{{box-sizing:border-box}}body{{font:17px/1.53 Arial,sans-serif;max-width:970px;margin:auto;padding:0 6%;color:#222337}}a,small,label,b{{color:#62448f}}header,footer,.row{{display:flex;justify-content:space-between;align-items:center;gap:14px;flex-wrap:wrap}}header,footer{{padding:22px 0;font-size:15px}}header a{{text-decoration:none;font-size:22px;font-weight:bold}}section,header{{border-bottom:1px solid #dedbe6}}section{{padding:32px 0}}h1,h2,h3{{line-height:1.15;letter-spacing:-.03em}}h1{{font-size:clamp(34px,5vw,56px);margin:16px 0}}h2{{font-size:28px;margin:0 0 16px}}h3{{font-size:20px;margin:8px 0 16px}}p{{margin:10px 0}}small,label{{font-weight:bold;font-size:12px;letter-spacing:.07em;text-transform:uppercase}}.grid{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}.grid div{{background:#f4f4f6;padding:14px 18px;border-radius:10px;overflow-wrap:anywhere}}.grid .new{{background:#f1ebfa}}article{{padding:16px 0;break-inside:avoid}}summary{{cursor:pointer;color:#614090;padding:14px 0;font-weight:bold}}table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}td,th{{padding:10px 5px;text-align:right;border-bottom:1px solid #ddd}}td:first-child,th:first-child{{text-align:left}}tr:last-child td{{font-weight:bold}}.note{{font-size:14px;color:#565465}}.big{{font-size:21px}}@media(max-width:620px){{.grid{{grid-template-columns:1fr}}body{{font-size:16px}}td,th{{font-size:14px}}}}@media print{{details{{display:none}}section{{padding:12px 0}}body{{font-size:11pt;padding:0}}h1{{font-size:26pt}}.big{{font-size:13pt}}table{{break-inside:avoid}}}}
</style></head><body><header><a href="https://savinova-ai.ru/">Savinova AI</a>Анастасия Савинова · Промпт-инженер</header>
<section><label>Учебный проект · Вокальная студия</label><h1>Как научить модель отвечать от лица администратора?</h1>
<p class="big">Ученик пишет о первом занятии. Ответ должен снять тревогу, обратиться к человеку на «Вы» и помочь ему сделать следующий шаг.</p>
<p>Я подготовила 120 учебных диалогов и дообучила ruGPT-3 Small методом LoRA. Проверила обе версии на 12 новых формулировках без подсказки о стиле.</p></section>
<section><h2>Один вопрос, две версии</h2>{example(headline)}<p class="note">В примерах текст обрезан перед первым знаком #. Полные ответы сохранены в журнале эксперимента.</p></section>
<section><h2>Что изменилось в речи</h2><table><thead><tr><th>Формальный признак</th><th>До</th><th>После</th></tr></thead><tbody>{table()}</tbody></table>
<p>Дословно совпали с учебными образцами — {repeat} из 12. В обучающей выборке было 24 варианта ответов на 120 вопросов. Все темы уже встречались при обучении.</p>
<p class="note">Счётчики рассчитаны по полным ответам. Учитываются формы «Вы», «Вас», «Вам», «Вами», «Ваш…» с прописной буквы. Показатели описывают форму ответа, а не его смысловую точность.</p></section>
<section><h2>Где модель ошиблась</h2>{example(problem)}<p>{h(analysis)}</p>
<details><summary>Посмотреть остальные 10 примеров</summary>{group(i for i in range(12) if i not in (headline,problem))}</details></section>
<section><h2>Как устроен эксперимент</h2><p>Данные синтетические. Реальные сообщения учеников не использовались. Базовые веса заморожены. Обучались 2 359 296 параметров адаптера, около 1,85% общего числа параметров модели с LoRA.</p>
<p>5 эпох на CPU, батч 8, AdamW, шаг 0,0005. Ранг 16, alpha 32, dropout 0,05. Средняя ошибка обучения по эпохам — {' → '.join(f'{v:.3f}'.replace('.',',') for v in loss)}. Это оценка на учебных данных.</p>
<p>Прототип работает локально. Для реальной записи потребуются проверка ответов, доступ к актуальному расписанию и подтверждение администратора.</p>
<p class="note"><a href="https://github.com/MrGAN12009/case2_code">Код преподавателя</a> · <a href="https://huggingface.co/ai-forever/rugpt3small_based_on_gpt2">Базовая модель</a></p></section>
{Path('manual.html').read_text(encoding='utf8')}<footer><a href="https://savinova-ai.ru/">К портфолио</a><a href="https://t.me/Plutonce">Обсудить проект</a></footer></body></html>""",encoding='utf8')
