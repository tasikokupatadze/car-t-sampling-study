import pandas as pd
cols=['Patient_ID','Product','response_3m','Nr_of_previous_treatmentlines','Time_since_last_treatment_minus_apheresis_in_days','B_count','total_cells','B_presence_30c_1percent']
m=pd.read_csv('m.gz',sep='\t',usecols=cols)
a=m[m.response_3m.isin(['R','NR'])][cols].drop_duplicates().sort_values('Patient_ID').reset_index(drop=True)
assert len(a)==a.Patient_ID.nunique()==52
a.Patient_ID=['g%03d'%(i+1) for i in range(len(a))]
a.columns=['Patient_ID','Product','response_3m','prior_lines','interval_days','B_count','total_cells','B_presence_30c_1percent']
a.to_csv('clinical52.csv',index=False)
