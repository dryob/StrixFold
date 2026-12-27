"""CPU-only replay of captured sorted rank1 expert rows. No tensor export."""
from collections import Counter
import ctypes as ct
import json
from pathlib import Path
import struct
import sys
import numpy as np

capture,cache=map(Path,sys.argv[1:3])
lib=ct.CDLL('./host.so')
lib.compare.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*9
lib.compare.restype=ct.c_int
with cache.open('rb') as f:
    f.seek(-16,2)
    end=f.tell()
    start,_=struct.unpack('<Q8s',f.read(16))
    f.seek(start)
    index={name:(shape,offset,size) for name,dt,shape,offset,size in json.loads(f.read(end-start)) if '.ffn.experts.' in name}
raw=np.memmap(cache,mode='r',dtype='u1')
lib.weights.argtypes=[ct.c_void_p,ct.c_int]
lib.weights.restype=ct.c_int
lib.init_lut()
counts=Counter()
shapes=set()
unique=set()
front=Counter()
for name,(shape,offset,size) in index.items():
    if name.startswith('layers.') and int(name.split('.')[1])<18 and name.endswith('|tr') and name.split('.')[5].split('|')[0] in ('w1','w3'):
        front[shape[2]//8]+=1
print('rank1 L0-17 w1/w3 K2:',dict(front),flush=True)

def params(layer,e):
    def param(proj,part):
        split='None|(1152, 2304)' if proj==2 else '(1152, 2304)|None'
        return index[f'layers.{layer}.ffn.experts.{e}.w{proj}|{split}|{part}']
    tensors=[param(*pair) for pair in ((1,'tr'),(3,'tr'),(1,'svh'),(3,'svh'),(2,'suh'))]
    bits=tensors[0][0][2]//16
    if tensors[0][0]!=[320,72,bits*16] or tensors[1][0]!=tensors[0][0] or bits not in (2,3,4):raise ValueError(tensors[:2])
    return bits,[raw.ctypes.data+off for _,off,_ in tensors]

for f in sorted(capture.glob('*.ids.r1')):
    pos,layer,_,_=f.name.split('.')
    def plane(name,dt,width):
        return np.memmap(capture/f'{pos}.{layer}.{name}.r1',mode='r',dtype=dt).reshape(-1,width)
    ids=plane('ids','<i4',6).ravel()
    order=plane('order','<i4',6).ravel()
    if not np.array_equal(order,np.argsort(ids,kind='stable')):raise ValueError('capture is not in place order')
    xg,xu,xd=[plane(name,'<f2',width)for name,width in [('xg',5120),('xu',5120),('xd',1152)]]
    first=0
    observed=ct.c_longlong(0)
    for e,hits in enumerate(np.bincount(ids).tolist()):
        if not hits:continue
        bits,args=params(layer,e)
        jobs=(hits+63)//64
        for j in range(jobs):
            n=hits//jobs+(j<hits%jobs)
            if n>32:
                counts['jobs']+=1
                counts['rows']+=n
                counts['blocks']+=(n+15)//16
                for li in (layer, int(layer)-18):
                    # Real L18/L19 captures plus L0/L1 3-bit weights at the
                    # same captured shapes; not a claim of L0/L1 activations.
                    kb,argv=params(li,e)
                    if (li,e) not in unique:
                        for ptr in argv[:2]:
                            if lib.weights(ptr,kb):raise ValueError((li,e,kb))
                            counts[f'K2={kb*2} states']+=5120*1152
                        unique.add((li,e))
                    if (kb,n) not in shapes:
                        err=lib.compare(n,kb,xg[first:].ctypes.data,xu[first:].ctypes.data,*argv,xd[first:].ctypes.data if li==layer else None,ct.byref(observed))
                        if err:raise RuntimeError((f.name,e,first,n,err))
                        shapes.add((kb,n))
                        counts['fp32']+=n*256
                        counts['xd_fp16']+=n*128
            first+=n
    if first!=len(ids):raise ValueError(first)
    counts['cpu_vs_stored_gpu_xd']+=observed.value
    print(f.name,'B3 vs B2 bits different=0; cumulative',dict(counts),flush=True)
print('covered lengths', {2*bits:sorted(n for k,n in shapes if bits==k)for bits in (2,3,4)})
