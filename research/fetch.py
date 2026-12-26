import time, concurrent.futures as cf
import FinanceDataReader as fdr, pandas as pd
START="2020-06-01"
k=fdr.StockListing('KRX'); print(k.columns.tolist(), len(k), flush=True)
k=k[~k['Name'].str.contains(r'스팩|우$|우B$|우C$',regex=True)]
k=k[k['Code'].str.fullmatch(r'\d{5}0')].sort_values('Marcap',ascending=False).head(500)
k[['Code','Name','Market','Marcap','Amount']].to_csv('listing.csv',index=False)
def get(c):
    for a in range(3):
        try:
            d=fdr.DataReader(c,START)[['Open','High','Low','Close','Volume']]; d['Code']=c; return d
        except Exception as e: err=e; time.sleep(2)
    print('fail',c,err,flush=True)
with cf.ThreadPoolExecutor(6) as p: fs=[x for x in p.map(get,k['Code']) if x is not None and len(x)]
for c in ('KS11','KQ11'):
    try: fs.append(get(c))
    except Exception as e: print(c,e)
d=pd.concat([f for f in fs if f is not None]).reset_index(); d.columns=['Date']+list(d.columns[1:])
d.to_parquet('prices.parquet'); print(d.Code.nunique(),len(d),d.Date.min(),d.Date.max(),flush=True)
print(d[d.Code.isin(['KS11','005930'])].groupby('Code').tail(2))
