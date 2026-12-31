# Packs the public all-MiniLM-L6-v2 weights (Apache-2.0) as 8-bit rows for encoder.js
import glob,json,struct,sys,numpy as np
src=glob.glob(sys.argv[1]+'/**/*.safetensors',recursive=True)[0]; b=open(src,'rb').read(); n=struct.unpack('<Q',b[:8])[0]; h=json.loads(b[8:8+n]); h.pop('__metadata__',None)
def get(k):
    i=h[k]; t={'F16':np.float16,'F32':np.float32}[i['dtype']]; a,z=i['data_offsets']; return np.frombuffer(b[8+n+a:8+n+z],t).reshape(i['shape']).astype(np.float32)
pre=next(k for k in h if k.endswith('embeddings.word_embeddings.weight'))[:-len('embeddings.word_embeddings.weight')]
names=['embeddings.word_embeddings.weight','embeddings.position_embeddings.weight','embeddings.token_type_embeddings.weight','embeddings.LayerNorm.weight','embeddings.LayerNorm.bias']
for l in range(6):
    p=f'encoder.layer.{l}.'
    for m in ('attention.self.query','attention.self.key','attention.self.value','attention.output.dense','attention.output.LayerNorm','intermediate.dense','output.dense','output.LayerNorm'): names+= [p+m+'.weight',p+m+'.bias']
out=bytearray(); man={}
def put(x):
    while len(out)%4: out.append(0)
    o=len(out); out.extend(x.tobytes()); return o
for k in names:
    a=get(pre+k)
    if k.endswith('position_embeddings.weight'): a=a[:160]
    if a.ndim==2:
        s=np.abs(a).max(1)/127; s[s==0]=1; man[k]=[list(a.shape),put(s.astype(np.float32)),put(np.round(a/s[:,None]).astype(np.int8))]
    else: man[k]=[list(a.shape),put(a)]
open('../site/minilm.bin','wb').write(out)
tk=json.load(open(glob.glob(sys.argv[2]+'/**/tokenizer.json',recursive=True)[0]))['model']['vocab']; v=[None]*len(tk)
for w,i in tk.items(): v[i]=w
json.dump({'tensors':man,'vocab':v},open('../site/minilm.json','w'),ensure_ascii=False,separators=(',',':'))
print(len(out)/1e6,'MB',len(v))
