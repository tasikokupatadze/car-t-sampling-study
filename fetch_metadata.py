import requests
from pathlib import Path
Path('geo').mkdir(exist_ok=True)
base='https://ftp.ncbi.nlm.nih.gov/geo/series/GSE267nnn/GSE267097/'
for key,suffix in [('m.gz','suppl/GSE267097_GEO_metadata.tsv.gz'),('GSE267097.gz','matrix/GSE267097_series_matrix.txt.gz')]:
    r=requests.get(base+suffix,timeout=150)
    r.raise_for_status()
    assert r.content[:2]==bytes([31,139])
    Path(key).write_bytes(r.content)
