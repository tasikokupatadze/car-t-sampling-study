"""Retrieve the two versioned CD4 and CD8 expression matrices."""
from pathlib import Path
def download():
    import requests, hashlib, time
    from concurrent.futures import ThreadPoolExecutor
    root=Path('mapping_inputs')
    root.mkdir(exist_ok=True)
    def get_ref(i):
        uid,size=[('dc2f02c5-4198-4170-a848-3ab185bd9891',2461168099),('56802705-49ab-48f5-91fc-5a22164a0b32',2356255140)][i]
        url=f'https://datasets.cellxgene.cziscience.com/{uid}.h5ad'
        # Use the versioned full download. For an interrupted transfer, retry in smaller blocks.
        fn=root/f'ref{i}.h5ad'
        chunk=16777216
        if fn.exists() and fn.stat().st_size==size:return fn
        partpath=root/f'ref{i}.part'
        if not partpath.exists():
            with partpath.open('wb') as f:f.truncate(size)
        def chunkget(j):
            marker=root/f'block_{i}_{j}.ok'
            if marker.exists():return
            start=j*chunk;end=min(size,start+chunk)
            for attempt in range(4):
                try:
                    with requests.get(url,headers={'Range':f'bytes={start}-{end-1}'},stream=True,timeout=(25,120)) as r:
                        r.raise_for_status()
                        if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{end-1}/{size}':
                            raise ValueError('Byte-range support is required.')
                        payload=r.content
                    if len(payload)!=end-start:raise IOError('Incomplete range')
                    with partpath.open('r+b') as dst:
                        dst.seek(start);dst.write(payload)
                    marker.touch()
                    return
                except Exception:
                    if attempt==3:raise
                    time.sleep(2**attempt)
        with ThreadPoolExecutor(9) as pool:list(pool.map(chunkget,range((size+chunk-1)//chunk)))
        partpath.replace(fn)
        for marker in root.glob(f'block_{i}_*.ok'):marker.unlink()
        return fn
    with ThreadPoolExecutor(2) as pool:print(list(pool.map(get_ref,[0,1])))
if __name__ == "__main__":
    download()
