"""Helpers for reading the versioned Li matrices."""
from pathlib import Path
import scipy.sparse as sp
import h5py, pandas as pd, numpy as np
def hcol(group,name):
    a=group[name]
    if isinstance(a,h5py.Group):
        return a['categories'].asstr()[:][a['codes'][:]]
    return a.asstr()[:]
def read_rows(group,start,end,ip):
    lo=int(ip[start]);hi=int(ip[end])
    return sp.csr_matrix((group['data'][lo:hi].astype('float32'),group['indices'][lo:hi],ip[start:end+1]-lo),
                            shape=(end-start,int(group.attrs['shape'][1])))
