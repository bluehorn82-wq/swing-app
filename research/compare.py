import sys,types,os
for n in ["yfinance"]: sys.modules.setdefault(n,types.ModuleType(n))
if "SYN" in os.environ: sys.modules["FinanceDataReader"]=types.ModuleType("FinanceDataReader")
sys.path.insert(0,os.getcwd())
import numpy as np,pandas as pd,daily_telegram as D
from numba import njit
d=pd.read_parquet("prices.parquet"); d["Date"]=pd.to_datetime(d.Date)
cal=pd.DatetimeIndex(sorted(d[d.Code=="KS11"].Date.unique())); T=len(cal)
L=pd.read_csv("listing.csv",dtype={"Code":str}).set_index("Code")
idx={c:d[d.Code==c].set_index("Date").Close.reindex(cal).ffill() for c in("KS11","KQ11")}
regL=((idx["KS11"]>idx["KS11"].rolling(20).mean())|(idx["KQ11"]>idx["KQ11"].rolling(20).mean())).to_numpy()
regN={k:(v>v.rolling(60).mean()).to_numpy() for k,v in idx.items()}
codes=[c for c in L.index if (d.Code==c).sum()>300]; N=len(codes)
F={k:np.full((N,T),np.nan) for k in["O","H","L","C","V","vr","rsi","ma20","ma60","hi","r5","amt","amt20","bk"]}
S=np.full((4,N,T),np.nan); g=dict(tuple(d.groupby("Code")))
fdr=sys.modules["FinanceDataReader"]; own=np.zeros((N,T),bool)
for a,c in enumerate(codes):
    x=g[c].set_index("Date").drop(columns="Code").sort_index(); x=x[~x.index.duplicated()]
    bad=(x.Open<=0)|(x.Volume<=0)
    for k in("Open","High","Low"): x.loc[bad,k]=x.loc[bad,"Close"]
    x=x.astype(float); fdr.DataReader=lambda *q,_x=x:_x
    f=D.get_chart_data(c,pd.Series(True,index=x.index,name="Market_OK"),800)
    C=f.Close; put=lambda k,s:F[k].__setitem__(a,s.reindex(cal).to_numpy(float))
    for k,s in dict(O=f.Open.where(~bad),H=f.High,L=f.Low,C=C,V=f.Volume,vr=f.Vol_Ratio,rsi=f.RSI,ma20=f.MA20,ma60=C.rolling(60).mean(),
        hi=C/f.High.rolling(250,min_periods=200).max(),r5=C/C.shift(5)-1,amt=C*f.Volume,amt20=(C*f.Volume).rolling(20).mean(),bk=C/f.High.rolling(20).max().shift(1)).items(): put(k,s)
    for p,w in enumerate(D.WEIGHT_PRESETS.values()):
        s=D.calc_scores(f,w); S[p,a]=s.Score.where(f.SpanB.notna()).reindex(cal).to_numpy(float)
    own[a]=regN["KQ11" if "KOSDAQ" in str(L.Market[c]) else "KS11"]
rk=lambda m:pd.DataFrame(m).rank(ascending=False).to_numpy()
top50=rk(F["amt"])<=50; liq=rk(F["amt20"])<=100
@njit
def ex(O,H,Lo,C,i,hold,tp,sl,nxt,cost):
    n=len(C)
    if i+hold>=n: return np.nan
    if nxt:
        ep=O[i+1]
        if not ep>0: return np.nan
    else: ep=C[i]
    st=ep*(1-sl/100); tg=ep*(1+tp/100); last=ep
    for j in range(i+1,i+hold+1):
        if not C[j]>0: continue
        last=C[j]
        if nxt and j>i+1 and O[j]>0:
            if O[j]<=st: return (O[j]/ep-1)*100-cost
            if O[j]>=tg: return (O[j]/ep-1)*100-cost
        if Lo[j]<=st: return -sl-cost
        if H[j]>=tg: return tp-cost
    return (last/ep-1)*100-cost
@njit
def legacy(sc,vr,rg,C,H,Lo,i0,i1,e,hold,tp,sl):
    w=0;n=0;i=i0
    while i<i1:
        if sc[i]>=e and vr[i]>=120 and rg[i]:
            ep=C[i];x=min(i+hold,i1);p=-1.
            for j in range(i+1,x+1):
                if Lo[j]<=ep*(1-sl/100): x=j;p=ep*(1-sl/100);break
                if H[j]>=ep*(1+tp/100): x=j;p=ep*(1+tp/100);break
            if p<0:p=C[x]
            n+=1; w+=((p/ep-1)*100-.2)>0; i=x+1
        else:i+=1
    return w,n
A=lambda k,a:F[k][a]
split=int(cal.searchsorted(pd.Timestamp("2024-07-01")))
print("기간",cal[0].date(),"~",cal[-1].date(),"| 종목",N,"| 채점구간 시작",cal[split].date())
for k,v in idx.items(): print(k,"채점구간 상승률 %.1f%%"%((v.iloc[-1]/v.iloc[split]-1)*100))
# ---- 지금 방식
rows=[]
for i in range(split,T-16):
    if not regL[i]: continue
    day=[]
    for a in np.where(top50[:,i]&(F["vr"][:,i]>=120))[0]:
        best=None
        for p in range(4):
            for e in(30,35,40,45):
                if not S[p,a,i]>=e: continue
                for h in(5,10,15):
                    for tp,sl in((6.,3.),(8.,4.),(10.,5.)):
                        w,n=legacy(S[p,a],A("vr",a),regL,A("C",a),A("H",a),A("L",a),max(0,i-540+77),i,e,h,tp,sl)
                        if n>=6 and w/n>=.6 and(best is None or w/n>best[0]): best=(w/n,h,tp,sl)
        if best: day.append((best[0],a)+best[1:])
    for wr,a,h,tp,sl in sorted(day,key=lambda z:-z[0])[:5]:
        q=(A("O",a),A("H",a),A("L",a),A("C",a),i,h,tp,sl)
        base=np.nanmean([ex(A("O",b),A("H",b),A("L",b),A("C",b),i,h,tp,sl,True,.35) for b in np.where(liq[:,i])[0]])
        rows.append((i,wr*100,ex(*q,False,.2),ex(*q,True,.35),base))
R=pd.DataFrame(rows,columns=["i","wr","close","open","base"]).dropna()
print("\n== 지금 방식 == 추천",len(R),"건")
print("표시승률 %.1f | 실제승률(그날종가) %.1f | 실제승률(다음날시가) %.1f"%(R.wr.mean(),(R.close>0).mean()*100,(R.open>0).mean()*100))
print("평균수익 종가 %.2f 시가 %.2f | 같은날 아무 종목 %.2f"%(R.close.mean(),R.open.mean(),R.base.mean()))
for lo,hi in((60,65),(65,75),(75,101)):
    q=R[(R.wr>=lo)&(R.wr<hi)]; print(f"  표시 {lo}~{hi}: {len(q)}건 실제 {(q.open>0).mean()*100:.1f}% 평균 {q.open.mean():.2f}")
# ---- 새 방식 후보
up=(F["C"]>F["ma20"])&(F["ma20"]>F["ma60"])
SG={"점수40+거래량120":(S[0]>=40)&(F["vr"]>=120),"점수40+거래량120+고가90%":(S[0]>=40)&(F["vr"]>=120)&(F["hi"]>=.9),
"정배열+고가95%+거래량150":up&(F["hi"]>=.95)&(F["vr"]>=150),"상승추세 눌림":(F["C"]>F["ma60"])&(F["r5"]<=-.05)&(F["hi"]>=.8),
"과매도 RSI30":F["rsi"]<30,"20일돌파+거래량200":(F["bk"]>1)&(F["vr"]>=200)}
EX={"10일 +10/-5":(10,10.,5.),"10일 익절없음/-7":(10,999.,7.),"15일 +20/-7":(15,20.,7.),"5일 익절없음/-5":(5,999.,5.)}
@njit
def allret(O,H,Lo,C,m,hold,tp,sl):
    out=np.full(C.shape,np.nan)
    for a in range(C.shape[0]):
        for i in range(C.shape[1]):
            if m[a,i]: out[a,i]=ex(O[a],H[a],Lo[a],C[a],i,hold,tp,sl,True,.35)
    return out
def nw(x,l):
    x=x-x.mean()+0; n=len(x); v=(x*x).mean()+2*sum((1-k/(l+1))*(x[k:]*x[:-k]).mean() for k in range(1,l+1)); return np.sqrt(max(v,1e-9)/n)
tab=[]
for en,(h,tp,sl) in EX.items():
    Z=allret(F["O"],F["H"],F["L"],F["C"],liq,h,tp,sl); B=np.nanmean(np.where(liq,Z,np.nan),0)
    for sn,m in SG.items():
        for rn,rg in(("항상",np.ones_like(own)),("지수60일선위",own)):
            M=m&liq&rg&~np.isnan(Z); W=np.where(M,-np.nan_to_num(F["hi"],nan=0),9.); r=np.argsort(np.argsort(W,0),0); P=M&(r<5)
            row=[sn,rn,en]
            for a,b in((250,split-16),(split,T)):
                z=np.where(P[:,a:b],Z[:,a:b],np.nan); ok=P[:,a:b].any(0); dm=np.nanmean(z[:,ok],0); xs=dm-B[a:b][ok]
                row+=[int(P[:,a:b].sum()),(z[P[:,a:b]]>0).mean()*100,dm.mean(),xs.mean(),xs.mean()/nw(xs,h)]
            tab.append(row)
c=["신호","장세","청산"]+[p+q for p in("학습_","채점_") for q in("건수","승률","평균","초과","t")]
tab=pd.DataFrame(tab,columns=c).sort_values("학습_t",ascending=False).round(2)
pd.set_option("display.width",250,"display.max_columns",30,"display.max_rows",60,"display.unicode.east_asian_width",True)
print("\n== 새 방식 후보 (학습구간 성적순) =="); print(tab.to_string(index=False))
print("학습 t와 채점 t 상관 %.2f"%tab["학습_t"].corr(tab["채점_t"]))
