"""Extract public county aggregates from the official CDSS dashboard and CF18.
Availability dates come from release logs, not report months. Latest-vintage
values are not guaranteed to equal the original preliminary figures."""
from pathlib import Path
from datetime import datetime
import re, calendar
import numpy as np
import pandas as pd
import openpyxl as ox
import os
p=Path(os.environ.get('SEVA_ECONOMIC_SOURCE_DIR','../private_data/economic_sources')).resolve()
w=ox.load_workbook(p/'dashboard.xlsx',read_only=True,data_only=True)
cols={'households':17,'persons':18,'benefits':29,'applications':39,'unemployment':10}
rows=[]
for r in w['Monthly'].iter_rows(min_row=3,max_col=40,values_only=True):
 if r[0]=='Orange' and isinstance(r[6],datetime) and r[6].year>=2022:
  rows.append({'month':pd.Timestamp(r[6]),**{k:r[i] for k,i in cols.items()}})
x=pd.DataFrame(rows).set_index('month').sort_index()
assert x.index.is_unique and len(x)>40
for k in cols:x[k]=pd.to_numeric(x[k],errors='coerce').where(lambda v:v>0)
# Parse only explicit updates; in the 2024-25 logs application updates sometimes
# appear in the county-validation comment without an explicit item. Accept those
# only if the comment mentions application data and the release explicitly lists
# a single household month, excluding the dates for which Orange is missing.
maps={k:{} for k in cols}
mnames={m.lower():i for i,m in enumerate(calendar.month_name) if i}
def months(l,d):
 s=l.split('(')[-1].split(')')[0]
 matches=list(re.finditer(r'\b('+'|'.join(mnames)+r')\b\s*(20\d{2})?',s,re.I))
 return [pd.Timestamp(int(m.group(2) or (matches[-1].group(2) if matches else None) or d.year),mnames[m.group(1).lower()],1) for m in matches]
def put(k,ms,d):
 for m in ms:
  if m not in x.index or d<=m:continue
  maps[k][m]=min(pd.Timestamp(d),maps[k].get(m,pd.Timestamp.max))
for d,s,c in w['Updates'].iter_rows(min_row=7,max_col=3,values_only=True):
 if not isinstance(d,datetime) or d.year<2022:continue
 c=str(c or '')
 hh=[]; apps=[]
 for l in str(s).splitlines():
  if re.search(r'\bCF Households data\b',l,re.I):
   hh=months(l,d)
   if re.search(r'CalFresh Household and Persons data are missing[^\n]*\bOrange\b',c,re.I):continue
   put('households',hh,d);put('persons',hh,d)
  if re.search(r'\bCF Dollars\b',l,re.I):
   if not re.search(r'CalFresh Household and Persons data are missing[^\n]*\bOrange\b',c,re.I):put('benefits',months(l,d),d)
  if re.search(r'\bTotal Applications Received data\b',l,re.I):
   apps=months(l,d)
   if not re.search(r'Application and Timeliness data are missing[^\n]*\bOrange\b',c,re.I):put('applications',apps,d)
  if re.search(r'\bUnemployment Data\b',l,re.I):put('unemployment',months(l,d),d)
 if not apps and len(hh)==1 and re.search(r'Application and Timeliness data are missing',c,re.I) and not re.search(r'Application and Timeliness data are missing[^\n]*\bOrange\b',c,re.I):
  put('applications',hh,d)
# Explicit report release dates for the churn indicator; no imputation from other counties.
cr=[]
for f in sorted(p.glob('cf18_*.xlsx')):
 a=ox.load_workbook(f,read_only=True,data_only=True)
 releases={pd.Timestamp(r[0]):pd.Timestamp(r[1]) for r in a['Release Summary'].iter_rows(min_row=5,max_col=3,values_only=True) if isinstance(r[0],datetime) and isinstance(r[1],datetime)}
 data=a[a.sheetnames[-1]]
 headers=next(data.iter_rows(min_row=6,max_row=6,values_only=True))
 ix={str(h).strip():i for i,h in enumerate(headers)}
 for r in data.iter_rows(min_row=7,values_only=True):
  if r[1]!='Orange' or not isinstance(r[0],datetime):continue
  m=pd.Timestamp(r[0]); vals=pd.to_numeric(pd.Series([r[ix['Cell '+str(i)]] for i in [1,2,21,22]]),errors='coerce')
  if m in releases and vals.notna().all() and (vals>=0).all() and vals.iloc[:2].sum()>0:
   cr.append({'month':m,'churn':vals.iloc[2:].sum()/vals.iloc[:2].sum(),'churn_release':max(releases[m],m+pd.DateOffset(months=2))})
cr=pd.DataFrame(cr).set_index('month').sort_index()
assert cr.index.is_unique
for k in cols:x[k+'_release']=pd.Series(maps[k])
x=x.join(cr)
# Supplement missing early benefit issuance from official DFA256 report tables.
for f in sorted(p.glob('dfa256_*.xlsx')):
 a=ox.load_workbook(f,read_only=True,data_only=True)
 releases={pd.Timestamp(r[0]):pd.Timestamp(r[1]) for r in a['Release Summary'].iter_rows(min_row=5,max_col=3,values_only=True) if isinstance(r[0],datetime) and isinstance(r[1],datetime)}
 data=a['Data_External']
 headers=next(data.iter_rows(min_row=6,max_row=6,values_only=True)); ix=headers.index('30')
 for r in data.iter_rows(min_row=7,values_only=True):
  if r[1]!='Orange' or not isinstance(r[0],datetime):continue
  m=pd.Timestamp(r[0]);value=pd.to_numeric(r[ix],errors='coerce')
  if m in x.index and m in releases and pd.notna(value) and value>0:
   if pd.isna(x.loc[m,'benefits']):
    x.loc[m,'benefits']=value
    x.loc[m,'benefits_release']=releases[m]
   else:
    assert abs(x.loc[m,'benefits']-value)<1, (m,x.loc[m,'benefits'],value)

# Food insecurity annual data from public contemporary reports/map, conservative release dates:
# 2021 Stacker 2023-07-13, 2022 UCI Health CHNA; MMG released 2024-05-15,
# 2023 MMG 2025-05-14, 2024 NIH HDPulse and MMG release 2026-07-28.
annual=pd.DataFrame({'year':[2021,2022,2023,2024],'rate':[8.4,10.4,11.6,12.2],
 'release':pd.to_datetime(['2023-07-13','2024-05-15','2025-05-14','2026-07-28'])})
annual.to_csv(p/'orange_food_insecurity_annual.csv',index=False)
x.to_csv(p/'orange_monthly_economics.csv')
print('Monthly coverage',x.index.min().date(),x.index.max().date(),len(x))
for k in list(cols)+['churn']:
 good=x[k].notna()&x[k+'_release'].notna()
 print(k,good.sum(),x.index[good].min(),x.index[good].max())
print('2023–26 latest rates and releases:')
print(x.loc['2023-01':, ['households','households_release','applications','applications_release','benefits','benefits_release','churn','churn_release']].to_string())
