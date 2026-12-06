"""따릉이 시간대별 대여량 예측: 시간별 대여량 + 기상(ASOS 서울) 결합 후 회귀 모델 3종 비교
사용: python src/model.py data/hourly_counts_2025.csv data/asos_seoul_108_hourly_2025.csv results
"""
import os
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.inspection import permutation_importance
plt.rcParams["font.family"]=["Malgun Gothic","AppleGothic","NanumGothic","DejaVu Sans"]; plt.rcParams["axes.unicode_minus"]=False
cnt_p, wx_p, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
cnt = pd.read_csv(cnt_p, parse_dates=["Time"])
w = pd.read_csv(wx_p, encoding="utf-8")
mp={"Temperature":"기온(°C)","Rainfall":"강수량(mm)","Wind":"풍속(m/s)","Humidity":"습도(%)","Snowfall":"적설(cm)","Solar":"일사(MJ/m2)","Visibility":"시정(10m)"}
wx=w[["일시"]+list(mp.values())].copy(); wx.columns=["Time"]+list(mp)
wx["Time"]=pd.to_datetime(wx.Time)
for c in ("Rainfall","Snowfall","Solar"): wx[c]=wx[c].fillna(0)
wx[["Temperature","Wind","Humidity","Visibility"]]=wx[["Temperature","Wind","Humidity","Visibility"]].interpolate(limit_direction="both")
df=cnt.merge(wx,on="Time",how="inner").sort_values("Time").reset_index(drop=True)
hol=pd.to_datetime(["2025-01-01","2025-01-27","2025-01-28","2025-01-29","2025-01-30","2025-03-01","2025-03-03","2025-05-05","2025-05-06","2025-06-03","2025-06-06","2025-08-15","2025-10-03","2025-10-06","2025-10-07","2025-10-08","2025-10-09","2025-12-25"])
df["Hour"]=df.Time.dt.hour; df["Month"]=df.Time.dt.month; df["Weekday"]=df.Time.dt.weekday
df["IsHoliday"]=((df.Weekday>=5)|df.Time.dt.normalize().isin(hol)).astype(int)
print("기간:",df.Time.min(),"~",df.Time.max(),"행:",len(df),"총 대여:",int(df.Count.sum()))
print(df.describe().T.round(2).to_string())
num=["Count","Hour",*mp]; corr=df[num].corr()
print("\nCount 상관계수\n",corr["Count"].sort_values(ascending=False).round(3).to_string())
corr.round(3).to_csv(f"{out}/corr.csv")
fig,ax=plt.subplots(figsize=(7,6)); im=ax.imshow(corr,cmap="RdBu_r",vmin=-1,vmax=1)
ax.set_xticks(range(len(num))); ax.set_xticklabels(num,rotation=60,ha="right"); ax.set_yticks(range(len(num))); ax.set_yticklabels(num)
for i in range(len(num)):
    for j in range(len(num)): ax.text(j,i,f"{corr.iloc[i,j]:.2f}",ha="center",va="center",fontsize=7)
fig.colorbar(im); ax.set_title("상관계수 히트맵 (2025)"); fig.tight_layout(); fig.savefig(f"{out}/01_corr.png",dpi=150); plt.close()
fig,ax=plt.subplots(figsize=(8,4))
for wk,lab in ((0,"평일"),(1,"주말·공휴일")): ax.plot(df[df.IsHoliday==wk].groupby("Hour").Count.mean(),marker="o",label=lab)
ax.set_xlabel("시간"); ax.set_ylabel("평균 대여량(건/시간)"); ax.set_title("시간대별 평균 대여량 (2025)"); ax.legend(); ax.set_xticks(range(0,24,2))
fig.tight_layout(); fig.savefig(f"{out}/02_hourly.png",dpi=150); plt.close()
mo=df.groupby("Month").Count.sum()/1e4; mt=df.groupby("Month").Temperature.mean()
fig,ax=plt.subplots(figsize=(8,4)); ax.bar(mo.index,mo.values,color="#4C72B0"); ax.set_ylabel("월 대여량(만 건)"); ax.set_xlabel("월"); ax.set_xticks(range(1,13))
a2=ax.twinx(); a2.plot(mt.index,mt.values,color="#DD8452",marker="o"); a2.set_ylabel("월평균 기온(°C)"); ax.set_title("월별 대여량과 기온 (2025)")
fig.tight_layout(); fig.savefig(f"{out}/05_monthly.png",dpi=150); plt.close()
# 평일(공휴일 제외) 18시, 비 없는 시간만: 기온 구간별 평균 대여량 (시간대·강수·휴일 영향을 고정해 기온 효과 확인)
t=df[(df.Rainfall==0)&(df.IsHoliday==0)&(df.Hour==18)].copy()
t["tb"]=pd.cut(t.Temperature,[-20,0,10,20,25,28,31,40],labels=["0 이하","0~10","10~20","20~25","25~28","28~31","31 초과"])
g=t.groupby("tb",observed=True).Count.agg(["mean","count","std"])
fig,ax=plt.subplots(figsize=(7,3.6)); ax.bar(g.index.astype(str),g["mean"],color="#4C72B0")
for i,(v,c) in enumerate(zip(g["mean"],g["count"])): ax.text(i,v+200,f"{v:,.0f}\n(n={c})",ha="center",fontsize=7.5)
ax.set_ylim(0,g["mean"].max()*1.2)
ax.set_xlabel("기온(°C)"); ax.set_ylabel("평균 대여량(건/시간)"); ax.set_title("평일(공휴일 제외) 18시, 비 없는 시간의 기온 구간별 평균 대여량")
fig.tight_layout(); fig.savefig(f"{out}/06_temp_18h.png",dpi=150); plt.close()
print("\n평일(공휴일 제외) 18시·무강수 기온 구간별 평균 대여량 (n=시간 수)\n",g.round(0).to_string())
print("31°C 초과 시간의 월:",t[t.Temperature>31].Month.value_counts().sort_index().to_dict())
g.round(1).to_csv(f"{out}/temp_18h.csv",encoding="utf-8-sig")
# 강수량별 평균 대여량 + 같은 시간대·휴일 여부의 무강수 평균 대비 비율(시간대 효과 보정)
df["rain"]=pd.cut(df.Rainfall,[-.1,0,1,5,100],labels=["0","0~1","1~5","5+"])
base=df[df.Rainfall==0].groupby(["Hour","IsHoliday"]).Count.mean().rename("base")
rr=df.join(base,on=["Hour","IsHoliday"]).assign(ratio=lambda d:d.Count/d.base)
re_=rr.groupby("rain",observed=True).agg(Count=("Count","mean"),n=("Count","size"),hour_adj_ratio=("ratio","mean")).round(3)
re_["Count"]=re_.Count.round(1); re_.to_csv(f"{out}/rain_effect.csv")
print("\n강수량별 평균 대여량 (hour_adj_ratio: 같은 시간대·휴일여부 무강수 평균 대비)\n",re_.to_string())
# 평일 낮(10~16시)만: 비가 올 때 대여량이 얼마나 줄어드는지 (낮 시간 정비·재배치 검토용)
dy=rr[(rr.IsHoliday==0)&rr.Hour.between(10,16)]
rd=dy.groupby("rain",observed=True).agg(Count=("Count","mean"),n=("Count","size"),hour_adj_ratio=("ratio","mean")).round(3)
rd["Count"]=rd.Count.round(1); rd.to_csv(f"{out}/rain_effect_weekday_daytime.csv")
print("\n평일 10~16시 강수량별 평균 대여량\n",rd.to_string())
df=df.drop(columns="rain")
X=df.drop(columns=["Time","Count"]); y=df.Count; k=int(len(df)*.8)
print("\n학습:",df.Time[0],"~",df.Time[k-1]," 검증:",df.Time[k],"~",df.Time.iloc[-1])
Xtr,Xte,ytr,yte=X[:k],X[k:],y[:k],y[k:]
def onehot(X):  # 선형회귀용: 시간대×휴일 원-핫 + 기온² (Hour를 숫자 하나로 넣으면 출퇴근 봉우리를 표현할 수 없음)
    Z=X.drop(columns=["Hour","Weekday","Month"]).copy(); Z["T2"]=X.Temperature**2
    hh=pd.get_dummies(X.Hour.astype(str)+"_"+X.IsHoliday.astype(str),prefix="HH",dtype=float)
    return pd.concat([Z,hh],axis=1).astype(float)
Zall=onehot(X)
models={"Linear Regression":(LinearRegression(),X),
 "Linear Regression (원-핫)":(LinearRegression(),Zall),
 "Random Forest":(RandomForestRegressor(n_estimators=300,random_state=42,n_jobs=-1),X),
 "Gradient Boosting":(GradientBoostingRegressor(n_estimators=400,learning_rate=.05,max_depth=4,random_state=42),X)}
# 단순 기준선: 지난주 같은 요일·같은 시각의 대여량 (168시간 전)
pn=y.shift(168)[k:]
rows=[["Naive (지난주 같은 시각)",np.nan,r2_score(yte,pn),np.sqrt(mean_squared_error(yte,pn)),mean_absolute_error(yte,pn)]]; fit={}
for n,(m,XX) in models.items():
    m.fit(XX[:k],ytr); p=m.predict(XX[k:]); fit[n]=(m,p)
    rows.append([n,r2_score(ytr,m.predict(XX[:k])),r2_score(yte,p),np.sqrt(mean_squared_error(yte,p)),mean_absolute_error(yte,p)])
res=pd.DataFrame(rows,columns=["모델","학습R2","R2","RMSE","MAE"]).round(3); print("\n모델 성능 (R2·RMSE·MAE는 검증 구간)\n",res.to_string(index=False))
res.to_csv(f"{out}/model_results.csv",index=False,encoding="utf-8-sig")
# 시계열 교차검증: 앞부분으로 학습하고 바로 뒤 876시간(약 5주)으로 검증하는 것을 5번 반복 (항상 과거→미래)
cv=[]
for i,(tr,va) in enumerate(TimeSeriesSplit(n_splits=5,test_size=876).split(X),1):
    for n in ("Linear Regression (원-핫)","Random Forest","Gradient Boosting"):
        m0,XX=models[n]; m0=type(m0)(**m0.get_params()).fit(XX.iloc[tr],y.iloc[tr])
        cv.append([i,str(df.Time[va[0]].date())+"~"+str(df.Time[va[-1]].date()),n,r2_score(y.iloc[va],m0.predict(XX.iloc[va])),mean_absolute_error(y.iloc[va],m0.predict(XX.iloc[va]))])
cv=pd.DataFrame(cv,columns=["fold","검증기간","모델","R2","MAE"]).round(3); cv.to_csv(f"{out}/cv_results.csv",index=False,encoding="utf-8-sig")
print("\n시계열 교차검증 (5겹)\n",cv.pivot(index=["fold","검증기간"],columns="모델",values="R2").to_string())
print("\n교차검증 평균\n",cv.groupby("모델")[["R2","MAE"]].agg(["mean","min","max"]).round(3).to_string())
best=res.dropna(subset=["학습R2"]).sort_values("R2",ascending=False).iloc[0]["모델"]; m,p=fit[best]
fig,ax=plt.subplots(figsize=(10,3.8)); s=slice(0,24*14)
ax.plot(df.Time[k:][s],yte.values[s],label="실제",lw=1.2); ax.plot(df.Time[k:][s],p[s],label="예측",lw=1.2); ax.legend()
ax.set_ylabel("대여량(건/시간)"); ax.set_title(f"{best}: 검증 구간 첫 2주 실제 vs 예측"); fig.tight_layout(); fig.savefig(f"{out}/03_pred.png",dpi=150); plt.close()
# 변수 중요도: 불순도 기반(학습 데이터) + 순열 중요도(검증 데이터, R² 감소량)
imp=pd.Series(m.feature_importances_,index=X.columns)
pi=permutation_importance(m,Xte,yte,n_repeats=10,random_state=42,n_jobs=-1)
fi=pd.DataFrame({"impurity":imp,"permutation":pi.importances_mean}).sort_values("impurity",ascending=False)
print("\n변수 중요도 (불순도 / 순열)\n",fi.round(3).to_string()); fi.round(4).to_csv(f"{out}/feature_importance.csv")
fig,axs=plt.subplots(1,2,figsize=(10,4.5))
fi.impurity.sort_values().plot.barh(ax=axs[0],color="#4C72B0"); axs[0].set_title("불순도 기반 (합계 1)")
fi.permutation.sort_values().plot.barh(ax=axs[1],color="#DD8452"); axs[1].set_title("순열 중요도 (검증 R² 감소량)")
fig.suptitle(f"{best} 변수 중요도"); fig.tight_layout(); fig.savefig(f"{out}/04_importance.png",dpi=150); plt.close()
# 잔차 분석 (실제 - 예측, 양수 = 과소예측)
te=df[k:].copy(); te["res"]=yte.values-p
print("\n잔차 평균:",round(te.res.mean(),1)," 월별:",te.groupby("Month").res.mean().round(1).to_dict())
pk=te[(te.IsHoliday==0)&te.Hour.isin([8,18])]
print("평일 8·18시 잔차 평균:",round(pk.res.mean(),1)," 실제 평균:",round(pk.Count.mean(),1)," 과소예측 비율:",round((pk.res>0).mean(),3))
te.groupby(["IsHoliday","Hour"]).res.agg(["mean","std"]).round(1).to_csv(f"{out}/residual_by_hour.csv")
fig,axs=plt.subplots(1,2,figsize=(11,3.8))
for wk,lab in ((0,"평일"),(1,"주말·공휴일")): axs[0].plot(te[te.IsHoliday==wk].groupby("Hour").res.mean(),marker="o",label=lab)
axs[0].axhline(0,color="gray",lw=.8); axs[0].set_xlabel("시간"); axs[0].set_ylabel("평균 잔차(건, +는 과소예측)"); axs[0].set_title("시간대별 평균 잔차"); axs[0].legend(); axs[0].set_xticks(range(0,24,2))
axs[1].scatter(p,te.res,s=4,alpha=.4); axs[1].axhline(0,color="gray",lw=.8); axs[1].set_xlabel("예측값(건/시간)"); axs[1].set_ylabel("잔차(건)"); axs[1].set_title("예측값 대비 잔차")
fig.suptitle(f"{best} 검증 구간 잔차 분석"); fig.tight_layout(); fig.savefig(f"{out}/07_residual.png",dpi=150); plt.close()
print("\n최고 모델:",best)
