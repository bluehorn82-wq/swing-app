# 월 1회 교체 투자 시험. 월말 종가로 고르고 다음 거래일 시가에 교체, 바뀐 비중만큼 비용(왕복 0.35%).
# 합격 기준(실행 전 확정): 앞/뒤 두 기간 모두 비교군(같은 시점 거래대금 상위 200 동일비중)과 코스피를 이기고, 전체 기간 비교군 대비 t >= 2
import numpy as np, pandas as pd
d=pd.read_parquet("prices.parquet"); d["Date"]=pd.to_datetime(d.Date); d=d.drop_duplicates(["Date","Code"])
bad=(d.Open<=0)|(d.Volume<=0); d.loc[bad,["Open","High"]]=np.nan
P={k:d.pivot(index="Date",columns="Code",values=k) for k in("Open","High","Close","Volume")}
cal=P["Close"]["KS11"].dropna().index; P={k:v.reindex(cal) for k,v in P.items()}
ix=P["Close"][["KS11","KQ11"]].ffill(); S=[c for c in P["Close"] if c not in("KS11","KQ11")]
C=P["Close"][S].ffill(limit=5); O=P["Open"][S]; H=P["High"][S]; amt=(C*P["Volume"][S]).rolling(60).mean(); r=C.pct_change(fill_method=None)
F={"52주 고가 근접":C/H.rolling(250,min_periods=200).max(),"12개월 상승률(최근 1달 제외)":C.shift(21)/C.shift(252)-1,"6개월 상승률(최근 1달 제외)":C.shift(21)/C.shift(126)-1,
"변동성 낮음":-r.rolling(120).std(),"1개월 급락 반등":-(C/C.shift(21)-1)}
F["고가 근접+변동성 낮음"]=F["52주 고가 근접"].rank(axis=1,pct=True)+F["변동성 낮음"].rank(axis=1,pct=True)
pos=pd.Series(range(len(cal)),index=cal); ends=[g.index[-1] for _,g in pos.groupby(cal.to_period("M"))]; ends=[e for e in ends if pos[e]>=252 and pos[e]+1<len(cal)]
if pos[ends[-1]]+22>len(cal): ends=ends[:-1]
up=ix["KS11"]>ix["KS11"].rolling(120).mean()
def run(score,n,timing=False):
    out=[];turn=[];old={}
    for a,b in zip(ends[:-1],ends[1:]):
        i,j=cal[pos[a]+1],cal[pos[b]+1]
        liq=amt.loc[a].nlargest(200).index; s=(score.loc[a,liq] if score is not None else pd.Series(1.,liq)).dropna(); s=s[O.loc[i,s.index].notna()]
        pick=list(s.nlargest(n).index) if score is not None else list(s.index)
        if timing and not up[a]: pick=[]
        end=O.loc[j,pick].fillna(C.loc[b,pick]); g=(end/O.loc[i,pick]-1).dropna()
        new={c:1/len(g) for c in g.index} if len(g) else {}
        t=sum(abs(new.get(c,0)-old.get(c,0)) for c in set(new)|set(old))/2 if (new or old) else 0
        out.append((g.mean() if len(g) else 0)-t*.0035); turn.append(t); old=new
    return pd.Series(out,index=ends[:-1]),np.mean(turn)
ko=P["Open"]["KS11"]; ks=pd.Series([ko[cal[pos[b]+1]]/ko[cal[pos[a]+1]]-1 for a,b in zip(ends[:-1],ends[1:])],index=ends[:-1])
ew,_=run(None,0); T_=pd.Timestamp("2024-06-01"); parts={"앞":ew.index<T_,"뒤":ew.index>=T_}
cagr=lambda x:((1+x).prod()**(12/len(x))-1)*100
mdd=lambda x:((1+x).cumprod()/(1+x).cumprod().cummax()-1).min()*100
res={"코스피 지수":(ks,0),"코스피+120일선 위에서만":(ks.where(up[ks.index],0),0),"비교군(상위200 동일비중)":(ew,_)}
for k,v in F.items(): res[k+" 20종목"]=run(v,20)
res["52주 고가 근접 20종목+120일선"]=run(F["52주 고가 근접"],20,True)
rows=[]
for k,(x,t) in res.items():
    e=x-ew; tt=e.mean()/(e.std()/np.sqrt(len(e))) if e.std()>0 else 0
    row=[k]+[f(x[m]) for m in parts.values() for f in(cagr,mdd)]+[(x>0).mean()*100,t*100,tt]
    ok=all(cagr(x[m])>max(cagr(ew[m]),cagr(ks[m])) for m in parts.values()) and tt>=2; rows.append(row+[ok])
print("기간",ew.index[0].date(),"~",ew.index[-1].date(),"개월",len(ew),{k:int(m.sum()) for k,m in parts.items()})
pd.set_option("display.width",220,"display.max_columns",20,"display.unicode.east_asian_width",True)
print("== 월간 시험 =="); print(pd.DataFrame(rows,columns=["방법","앞_연수익","앞_최대낙폭","뒤_연수익","뒤_최대낙폭","이긴달%","월교체%","t","합격"]).round(1).to_string(index=False)); print("== 끝 ==")
