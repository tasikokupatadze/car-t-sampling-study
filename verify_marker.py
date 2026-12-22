import pandas as pd
m=pd.read_csv('m.gz',sep='\t',usecols=['Patient_ID','response_3m','B_presence_30c_1percent','total_cells','B_count'])
t=m[m.response_3m.isin(['R','NR'])].drop_duplicates().sort_values('Patient_ID').reset_index(drop=True)
t.Patient_ID=['g%03d'%(i+1) for i in range(len(t))]
t.to_csv('geo/reference_rule.csv',index=False)
