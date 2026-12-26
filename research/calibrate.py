# 종목 상태별 과거 승률표. 앞 기간으로 예측한 승률이 뒤 기간에서 맞는지(보정) 확인하고 전체 기간 표를 출력한다.
# 판정 기준(실행 전 확정): 앞/뒤 두 기간 모두 거래당 평균 > 0 이고 같은 날 전체 평균보다 높고, 전체 기간 초과수익 t >= 2 이면 '분할매수 관점', 아니면 '관망'
import json
import numpy as np
def nw(x,l):
    x=x-x.mean(); n=len(x); return np.sqrt(max((x*x).mean()+2*sum((1-k/(l+1))*(x[k:]*x[:-k]).mean() for k in range(1,l+1)),1e-9)/n)
src=open("research/compare.py",encoding="utf-8").read(); exec(src[:src.index("# ---- 지금 방식")])
exec(src[src.index("@njit\ndef allret"):src.index("def nw(")])
C,O,H,Lo=(F[k] for k in "COHL"); ok=(F["amt20"]>=1e9)&~np.isnan(F["hi"])&~np.isnan(F["ma60"])
trend=np.where((C>F["ma20"])&(F["ma20"]>F["ma60"]),2,np.where(C>F["ma60"],1,0))
atr=pd.DataFrame(((H-Lo)/C).T).rolling(20).mean().to_numpy().T
tr=np.zeros_like(ok); tr[:,250:split-16]=True; te=np.zeros_like(ok); te[:,split:]=True
c1,c2=np.nanquantile(atr[ok&tr],[1/3,2/3]); vb=np.where(atr<=c1,0,np.where(atr<=c2,1,2))
hot=((F["hi"]>=.95)&(F["vr"]>=150)).astype(int); mk=own.astype(int)
B=trend*18+vb*6+mk*3+np.where(hot==1,2,np.where(F["hi"]>=.85,1,0))
name=lambda b:f"추세{b//18} 변동{b%18//6} 시장{b%6//3} 위치{b%3}"
PL={"5일 +5/-5":(5,5.,5.),"10일 +5/-10":(10,5.,10.),"10일 +7/-7":(10,7.,7.),"10일 +10/-5":(10,10.,5.),"15일 +20/-7":(15,20.,7.)}
out={"cut":[float(c1),float(c2)],"plans":{}}
def tstat(X,m,h):
    d=m.any(0); v=np.nanmean(np.where(m,X,np.nan)[:,d],0); return float(v.mean()/nw(v,h)) if d.sum()>60 else 0.
print("변동성 경계 %.4f %.4f"%(c1,c2),"표본",int((ok&tr).sum()),int((ok&te).sum()))
for pn,(h,tp,sl) in PL.items():
    Z=allret(O,H,Lo,C,ok,h,tp,sl); good=ok&~np.isnan(Z); dm=np.nanmean(np.where(good,Z,np.nan),0); X=Z-dm
    R=[]
    for b in range(54):
        q=[good&s&(B==b) for s in(tr,te)]; n=[int(m.sum()) for m in q]
        if min(n)<200: continue
        R.append([b,n[0],n[1]]+[float(f(Z[m])) for f in(lambda z:(z>0).mean()*100,np.mean) for m in q]+[float(X[m].mean()) for m in q]+[tstat(X,q[0]|q[1],h)])
    R=pd.DataFrame(R,columns=["b","n1","n2","w1","w2","a1","a2","x1","x2","t"])
    R["buy"]=(R.a1>0)&(R.a2>0)&(R.x1>0)&(R.x2>0)&(R.t>=2); pick=(R.a1>0)&(R.x1>0)
    g=lambda c,n,m:np.average(R[c][m],weights=R[n][m]) if m.any() else np.nan; al=R.b>=0
    print(f"\n== {pn} == 전체승률 앞 {g('w1','n1',al):.1f} 뒤 {g('w2','n2',al):.1f} | 평균 {g('a1','n1',al):.2f} / {g('a2','n2',al):.2f} | 승률 예측오차 {np.average(abs(R.w1-R.w2),weights=R.n2):.1f}%p | 앞뒤 승률 상관 {R.w1.corr(R.w2):.2f} 초과 상관 {R.x1.corr(R.x2):.2f}")
    print(f"  앞 기간만으로 '매수' 판정한 상태의 뒤 기간: 승률 {g('w2','n2',pick):.1f} 평균 {g('a2','n2',pick):.2f} 초과 {g('x2','n2',pick):.2f} | 나머지 평균 {g('a2','n2',~pick):.2f} 초과 {g('x2','n2',~pick):.2f}")
    for lo,hi in((0,35),(35,40),(40,45),(45,50),(50,55),(55,60),(60,65),(65,70),(70,101)):
        m=(R.w1>=lo)&(R.w1<hi)
        if m.any(): print(f"  예측 {lo}~{hi}%: 실제 {g('w2','n2',m):.1f}% (n={int(R.n2[m].sum())}) 평균 {g('a2','n2',m):.2f}")
    print("  두 기간 통과:",[(name(int(r.b)),int(r.n1+r.n2),round(r.w1,1),round(r.w2,1),round(r.a1,2),round(r.a2,2),round(r.t,1)) for r in R[R.buy].itertuples()])
    out["plans"][pn]={int(r.b):[int(r.n1+r.n2),round((r.w1*r.n1+r.w2*r.n2)/(r.n1+r.n2),1),round((r.a1*r.n1+r.a2*r.n2)/(r.n1+r.n2),2),int(r.buy)] for r in R.itertuples()}
print("JSON:"+json.dumps(out,ensure_ascii=False,separators=(",",":")))
