"""Recompute the source-defined blood marker estimates directly from GSE267097."""
from pathlib import Path
import pandas as pd
import requests
from scipy.stats import binomtest, hypergeom, fisher_exact

def main():
    data = Path("m.gz")
    if not data.exists():
        url = ("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE267nnn/"
               "GSE267097/suppl/GSE267097_GEO_metadata.tsv.gz")
        resp = requests.get(url, timeout=120)
        resp.raise_for_status()
        data.write_bytes(resp.content)
    cols = ["Patient_ID", "response_3m", "B_count", "total_cells", "B_presence_30c_1percent"]
    a = pd.read_csv(data, sep="\t", usecols=cols).drop_duplicates()
    a = a[a.response_3m.isin(["R","NR"])]
    assert a.Patient_ID.is_unique and len(a) == 52
    flag = (a.B_count >= 30) & (100*a.B_count >= a.total_cells)
    assert flag.equals(a.B_presence_30c_1percent.eq("B_cell_positive"))
    u = a.response_3m.eq("R")
    tp, fp = int(sum(flag & u)), int(sum(flag & ~u))
    fn, tn = int(sum(~flag & u)), int(sum(~flag & ~u))
    print("TP FP FN TN", tp, fp, fn, tn)
    for label,den in [("PPV", tp+fp), ("Sensitivity", tp+fn)]:
        print(label, tp/den, binomtest(tp,den).proportion_ci(method="exact"))
    print("One-sided hypergeometric", hypergeom.sf(tp-1,len(u),sum(u),sum(flag)))
    print("Two-sided Fisher", fisher_exact([[tp,fp],[fn,tn]])[1])

if __name__ == "__main__":
    main()
