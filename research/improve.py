# 현재 규칙에서 한 가지씩만 바꿔 비교. 합격 기준(실행 전 확정): 두 기간 모두 '초과'가 현재 규칙보다 높고, 채점 t >= 2
import os
src=open("research/compare.py",encoding="utf-8").read(); exec(src[:src.index("# ---- 지금 방식")])
C,O,H,Lo,V=(F[k] for k in "COHLV"); df=lambda m:pd.DataFrame(m.T)
base=(C>F["ma20"])&(F["ma20"]>F["ma60"])&(F["hi"]>=.95)&(F["vr"]>=150)
lm=np.where(liq,1.,np.nan)
breadth=np.nanmean(np.where(liq,C>F["ma60"],np.nan),0)>.5
r120=np.full_like(C,np.nan); r120[:,120:]=C[:,120:]/C[:,:-120]-1
rs=pd.DataFrame(r120*lm).rank(pct=True).to_numpy()>=.8
rng=(H-Lo)/C; atr=df(rng).rolling(20).mean().to_numpy().T; lowv=atr<=np.nanmedian(atr*lm,0)
strong=(C-Lo)>=.7*(H-Lo)
gap=np.full_like(C,np.nan); gap[:,:-1]=O[:,1:]/C[:,:-1]-1
@njit
def run(O,H,Lo,C,m,hold,tp,sl,lim):
    out=np.full(C.shape,np.nan)
    for a in range(C.shape[0]):
        for i in range(C.shape[1]):
            if not m[a,i] or i+hold+3>=C.shape[1]: continue
            if lim==0: out[a,i]=ex(O[a],H[a],Lo[a],C[a],i,hold,tp,sl,True,.35); continue
            want=C[a,i]*(1-lim/100)      # 3거래일 안에 눌리면 지정가 매수. 체결일 고가는 순서를 몰라 익절로 치지 않음
            for k in range(i+1,i+4):
                if O[a,k]>0 and Lo[a,k]<=want:
                    ep=min(want,O[a,k]); st=ep*(1-sl/100); tg=ep*(1+tp/100)
                    if Lo[a,k]<=st: out[a,i]=-sl-.35; break
                    r=np.nan
                    for j in range(k+1,min(k+hold,C.shape[1])):
                        if not C[a,j]>0: continue
                        if O[a,j]>0 and (O[a,j]<=st or O[a,j]>=tg): r=O[a,j]/ep; break
                        if Lo[a,j]<=st: r=st/ep; break
                        if H[a,j]>=tg: r=tg/ep; break
                    if np.isnan(r): r=C[a,min(k+hold-1,C.shape[1]-1)]/ep
                    out[a,i]=(r-1)*100-.35; break
    return out
def nw(x,l):
    x=x-x.mean(); n=len(x); return np.sqrt(max((x*x).mean()+2*sum((1-k/(l+1))*(x[k:]*x[:-k]).mean() for k in range(1,l+1)),1e-9)/n)
one=np.ones_like(base); D15=(15,20.,7.,0.)
T_={"현재 규칙":(one,D15),"청산 +5/-7":(one,(15,5.,7.,0.)),"청산 +7/-7":(one,(15,7.,7.,0.)),"청산 +5/-10":(one,(15,5.,10.,0.)),"청산 +10/-10":(one,(15,10.,10.,0.)),
"시장 절반 이상 상승추세":(one&breadth,D15),"최근 5일 +15% 미만":(F["r5"]<.15,D15),"종가가 당일 고가권":(strong,D15),"6개월 상승률 상위 20%":(rs,D15),"변동성 낮은 절반":(lowv,D15),
"시가 +3% 넘으면 포기":(gap<=.03,D15),"3% 눌리면 매수(3일)":(one,(15,20.,7.,3.))}
rows=[]; cache={}
for n,(m,x) in T_.items():
    if x not in cache: cache[x]=run(O,H,Lo,C,liq,*x)
    Z=cache[x]
    # 순위(하루 5개)는 매수 전 알 수 있는 정보로만 정하고, 시가 포기와 미체결은 그 뒤에 빠짐
    pre=base&liq&(one if n.startswith("시가") else m); W=np.where(pre,-np.nan_to_num(F["hi"]),9.); P=pre&(np.argsort(np.argsort(W,0),0)<5)&m&~np.isnan(Z)
    B=np.nanmean(np.where(liq,Z,np.nan),0); row=[n]
    for a,b in((250,split-18),(split,T)):
        z=np.where(P[:,a:b],Z[:,a:b],np.nan); ok=P[:,a:b].any(0); dm=np.nanmean(z[:,ok],0); xs=dm-B[a:b][ok]
        row+=[int(P[:,a:b].sum()),(z[P[:,a:b]]>0).mean()*100,z[P[:,a:b]].mean(),xs.mean(),xs.mean()/nw(xs,15)]
    be=(x[2]+.35)/(x[1]+x[2])*100; rows.append(row+[be])
c=["방법"]+[p+q for p in("학습_","채점_") for q in("건수","승률","평균","초과","t")]+["본전승률"]
t=pd.DataFrame(rows,columns=c); b0=t.iloc[0]
t["합격"]=(t["학습_초과"]>b0["학습_초과"])&(t["채점_초과"]>b0["채점_초과"])&(t["채점_t"]>=2)
pd.set_option("display.width",250,"display.max_columns",30,"display.unicode.east_asian_width",True); print("== 개선 시험 =="); print(t.round(2).to_string(index=False)); print("== 끝 ==")
