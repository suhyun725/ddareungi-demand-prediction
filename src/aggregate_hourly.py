"""월별 대여이력 CSV(서울 열린데이터광장)를 시간별 대여 건수로 집계
사용: python src/aggregate_hourly.py <대여이력_CSV_폴더> data/hourly_counts_2025.csv
파일이 커서(월 300~750MB) 한 파일씩, '대여일시' 열만 청크 단위로 읽습니다.
"""
import sys, glob, os
import pandas as pd

def hourly_counts(path):
    for enc in ("utf-8-sig", "cp949"):
        try:
            cols = pd.read_csv(path, nrows=2, encoding=enc).columns
            break
        except UnicodeDecodeError:
            continue
    tcol = [c for c in cols if "대여일시" in c][0]
    vc = None
    for ch in pd.read_csv(path, usecols=[tcol], encoding=enc, dtype=str, chunksize=2_000_000):
        s = ch[tcol].str.slice(0, 13).value_counts()          # 'YYYY-MM-DD HH'
        vc = s if vc is None else vc.add(s, fill_value=0)
    return vc

if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    files = sorted(glob.glob(os.path.join(src, "*.csv")))
    if not files:
        raise SystemExit("CSV 파일이 없습니다: " + src)
    total = None
    for f in files:
        vc = hourly_counts(f)
        total = vc if total is None else total.add(vc, fill_value=0)
        print(os.path.basename(f), int(vc.sum()), "건")
    d = total.rename("Count").rename_axis("H").reset_index()
    d["Time"] = pd.to_datetime(d.H + ":00:00", errors="coerce")
    d = d.dropna()
    d = d[d.Time.dt.year == 2025][["Time", "Count"]].sort_values("Time")
    d["Count"] = d.Count.astype(int)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    d.to_csv(out, index=False)
    print("저장:", out, len(d), "시간,", int(d.Count.sum()), "건")
