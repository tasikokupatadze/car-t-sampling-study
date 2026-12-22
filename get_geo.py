import csv,requests,gzip,concurrent.futures,time
from pathlib import Path
root=Path('geo')
a={r[0]:r[1:] for r in csv.reader(gzip.open('GSE267097.gz','rt'),delimiter='\t') if r and (r[0]=='!Sample_title' or r[0].startswith('!Sample_supplementary_file_'))}
jobs=[]
for i,t in enumerate(a['!Sample_title']):
 if i>=22:print(i,t)
 if 'gene_expression' in t or ('Bulk' not in t and 'hashing' not in t):
    for k in range(1,5):
        f=a['!Sample_supplementary_file_'+str(k)][i]
        if f.startswith('ftp'):jobs.append(f.replace('ftp://','https://'))
def fetch(url):
    f=root/url.split('/')[-1]
    if f.exists():return
    for j in range(4):
        try:
            with requests.get(url,timeout=100,stream=True) as r:
                r.raise_for_status()
                with f.with_suffix('.temp').open('wb') as out:
                    for b in r.iter_content(1024*512):out.write(b)
                f.with_suffix('.temp').replace(f)
            return
        except Exception as e:print(str(e)[:100]);time.sleep(2**j)
    print('Failed',url)
print(len(jobs),jobs[-3:])
with concurrent.futures.ThreadPoolExecutor(5) as p:list(p.map(fetch,jobs))
