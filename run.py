"""PEcf10. CPU experiment; launch from this directory."""
import os,sys,json,random,time,hashlib,importlib.util,urllib.request
from pathlib import Path
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM,set_seed
from peft import PeftModel
torch.set_num_threads(4)
set_seed(42)
BASE='ai-forever/rugpt3small_based_on_gpt2'
REV='a9307e696cd3c5b7f953ff4cb19d76a4d81821d5'
def teacher():
    rev='6e891b7d8ee536bc7dd0592107b31e1b107ff3b5'
    p=Path(os.getenv('TEACHER_FILE','teacher_train.py'))
    if not p.exists():
        urllib.request.urlretrieve(f'https://raw.githubusercontent.com/MrGAN12009/case2_code/{rev}/fine_tuning/train.py',p)
    assert hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()=='7595166a4ab90fcbd77f39bb02824161d86a2897f9e94294099812b120f0c1dc'
    spec=importlib.util.spec_from_file_location('teacher_train',p)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod
def save(path,data):
    Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
src=os.getenv('BASE_DIR',BASE)
tok=AutoTokenizer.from_pretrained(src,revision=REV)
model=AutoModelForCausalLM.from_pretrained(src,revision=REV,weights_only=True,attn_implementation='sdpa')
def prefix(q):return '### Instruction:\n'+q+'\n\n### Response:\n'
@torch.inference_mode()
def reply(qq):
    model.eval()
    tok.padding_side='left'
    enc=tok([prefix(q) for q in qq],padding=True,return_tensors='pt')
    out=model.generate(**enc,max_new_tokens=48,do_sample=False,pad_token_id=0,eos_token_id=2)
    return tok.batch_decode(out[:,enc.input_ids.shape[1]:],skip_special_tokens=True)
if '--train' not in sys.argv:
    model=PeftModel.from_pretrained(model,'adapter')
    if '--eval' in sys.argv:
        rows=json.loads(Path('results.json').read_text(encoding='utf8'))
        preds=reply([r['instruction'] for r in rows])
        print('Совпадений:',sum(r['after']==s for r,s in zip(rows,preds)),'из',len(rows))
    else:
        while True:
            q=input('Ученик (Enter для выхода): ').strip()
            if not q:break
            print(reply([q[:400]])[0])
    sys.exit()
module=teacher()
data=module.load_dataset_from_file('train.json')
tests=json.loads(Path('test.json').read_text(encoding='utf8'))
qs=[r['instruction'] for r in tests]
assert not set(qs)&{r['instruction'] for r in data}
for t,a in zip(tests,reply(qs)):t['before']=a
save('results.json',tests)
model=module.setup_lora(model,r=16,lora_alpha=32,lora_dropout=0.05)
params=[p for p in model.parameters() if p.requires_grad]
print('Trainable:',sum(p.numel() for p in params))
opt=torch.optim.AdamW(params,lr=0.0005)
pairs=[]
for row in data:
    x=tok.encode(prefix(row['instruction']))
    y=tok.encode(row['output'])+[2]
    pairs.append((x+y,[-100]*len(x)+y))
history=[]
for epoch in range(1,6):
    model.train()
    random.shuffle(pairs)
    losses=[]
    for j in range(0,len(pairs),8):
        batch=pairs[j:j+8];n=max(len(x) for x,y in batch)
        ids=torch.tensor([x+[0]*(n-len(x)) for x,y in batch])
        labels=torch.tensor([y+[-100]*(n-len(y)) for x,y in batch])
        opt.zero_grad()
        loss=model(input_ids=ids,attention_mask=ids.ne(0).long(),labels=labels,use_cache=False).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.0)
        opt.step()
        losses.append(loss.item())
        if j%40==0:print(epoch,j,loss.item())
    history.append(sum(losses)/len(losses));print('mean loss',history[-1])
    save('loss.json',history)
    model.save_pretrained('adapter',save_embedding_layers=False)
for t,a in zip(tests,reply(qs)):t['after']=a
save('results.json',tests)
