"""따릉이 시간대별 대여량 예측: 시간별 대여량 + 기상(ASOS 서울) 결합 후 회귀 모델 3종 비교
사용: python src/model.py data/hourly_counts_2025.csv data/asos_seoul_108_hourly_2025.csv results
"""
import os
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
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
# 평일 18시, 비 없는 시간만: 기온 구간별 평균 대여량 (시간대·강수 영향을 고정해 기온 효과 확인)
t=df[(df.Rainfall==0)&(df.Weekday<5)&(df.Hour==18)].copy()
t["tb"]=pd.cut(t.Temperature,[-20,0,10,20,25,28,31,40],labels=["0 이하","0~10","10~20","20~25","25~28","28~31","31 초과"])
g=t.groupby("tb",observed=True).Count.mean()
fig,ax=plt.subplots(figsize=(7,3.6)); ax.bar(g.index.astype(str),g.values,color="#4C72B0")
for i,v in enumerate(g.values): ax.text(i,v+200,f"{v:,.0f}",ha="center",fontsize=8)
ax.set_xlabel("기온(°C)"); ax.set_ylabel("평균 대여량(건/시간)"); ax.set_title("평일 18시, 비 없는 날의 기온 구간별 평균 대여량")
fig.tight_layout(); fig.savefig(f"{out}/06_temp_18h.png",dpi=150); plt.close()
print("\n평일 18시·무강수 기온 구간별 평균 대여량\n",g.round(0).to_string())
df.assign(rain=pd.cut(df.Rainfall,[-.1,0,1,5,100],labels=["0","0~1","1~5","5+"])).groupby("rain",observed=True).Count.mean().round(1).to_csv(f"{out}/rain_effect.csv")
print("\n강수량별 평균 대여량\n",pd.read_csv(f"{out}/rain_effect.csv").to_string(index=False))
X=df.drop(columns=["Time","Count"]); y=df.Count; k=int(len(df)*.8)
print("\n학습:",df.Time[0],"~",df.Time[k-1]," 검증:",df.Time[k],"~",df.Time.iloc[-1])
Xtr,Xte,ytr,yte=X[:k],X[k:],y[:k],y[k:]
models={"Linear Regression":LinearRegression(),"Random Forest":RandomForestRegressor(n_estimators=300,random_state=42,n_jobs=-1),
 "Gradient Boosting":GradientBoostingRegressor(n_estimators=400,learning_rate=.05,max_depth=4,random_state=42)}
rows,fit=[],{}
for n,m in models.items():
    m.fit(Xtr,ytr); p=m.predict(Xte); fit[n]=(m,p)
    rows.append([n,r2_score(yte,p),np.sqrt(mean_squared_error(yte,p)),mean_absolute_error(yte,p)])
res=pd.DataFrame(rows,columns=["모델","R2","RMSE","MAE"]).round(3); print("\n모델 성능\n",res.to_string(index=False))
res.to_csv(f"{out}/model_results.csv",index=False,encoding="utf-8-sig")
best=res.sort_values("R2",ascending=False).iloc[0]["모델"]; m,p=fit[best]
fig,ax=plt.subplots(figsize=(10,3.8)); s=slice(0,24*14)
ax.plot(df.Time[k:][s],yte.values[s],label="실제",lw=1.2); ax.plot(df.Time[k:][s],p[s],label="예측",lw=1.2); ax.legend()
ax.set_ylabel("대여량(건/시간)"); ax.set_title(f"{best}: 검증 구간 첫 2주 실제 vs 예측"); fig.tight_layout(); fig.savefig(f"{out}/03_pred.png",dpi=150); plt.close()
imp=pd.Series(m.feature_importances_,index=X.columns).sort_values(); print("\n변수 중요도\n",imp[::-1].round(3).to_string())
imp[::-1].round(4).to_csv(f"{out}/feature_importance.csv")
fig,ax=plt.subplots(figsize=(7,5)); imp.plot.barh(ax=ax,color="#4C72B0"); ax.set_title(f"{best} 변수 중요도")
fig.tight_layout(); fig.savefig(f"{out}/04_importance.png",dpi=150); plt.close()
print("\n최고 모델:",best)
