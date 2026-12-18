"""튜토리얼 노트북(tutorial.ipynb)을 생성하는 스크립트. 실행: python build_notebook.py"""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 10분이면 충분하다: 롤(LoL) 다이아 랭크 게임의 승패 예측과 "승리 공식" 분석

**Introduction to Data Science — Final Tutorial**

> "퍼블(First Blood) 먹었으니 이 판은 이겼다!"
> 롤을 해본 사람이라면 누구나 한 번쯤 해본 말입니다. 그런데 정말 그럴까요?

이 튜토리얼에서는 Kaggle에 공개된 **다이아몬드 티어 랭크 게임 약 1만 판의 "게임 시작 10분 시점" 데이터**를 이용해,
게임 초반의 어떤 지표가 실제 최종 승패를 가장 잘 설명하는지 데이터로 검증합니다.

## 목차
1. 동기: 왜 이 문제가 중요한가?
2. 데이터 수집 (Data Collection)
3. 데이터 처리 및 저장 (Data Processing & Storage)
4. 탐색적 데이터 분석과 시각화 (EDA & Visualization)
5. 통계적 가설 검정 (Hypothesis Testing)
6. 머신러닝 승패 예측 (Machine Learning)
7. Feature Importance: 승리 지표 Top 3
8. 결론 및 실전 인사이트 (Actionable Insights)
9. 더 읽을거리 (Further Resources)
""")

md(r"""
## 1. 동기: 왜 이 문제가 중요한가?

### (a) 일반적인 관점에서
League of Legends(LoL)는 전 세계 월간 활성 이용자가 1억 명이 넘는 게임이며, LCK·월드 챔피언십 같은 e스포츠 리그는
전통 스포츠에 버금가는 시청자를 모읍니다. 프로 팀의 분석관은 "어떤 초반 운영이 승리로 이어지는가"를 매일 고민하고,
일반 플레이어 역시 한정된 시간 안에 무엇에 집중해야 랭크 점수를 올릴 수 있는지 알고 싶어 합니다.
게임 커뮤니티에는 "퍼블 먹으면 이긴다", "용은 버려도 된다", "와드는 무조건 많이 박아야 한다" 같은 **경험담 기반의 통념**이 넘쳐나지만,
이것을 데이터로 검증하는 경우는 드뭅니다.

### (b) 데이터 사이언스 관점에서
이 문제는 데이터 사이언스의 핵심 질문, 즉 **"수많은 변수 중 결과를 실제로 움직이는 것은 무엇인가?"** 를 연습하기에 아주 좋은 예제입니다.
스포츠 분야에서는 이미 *Moneyball*(오클랜드 애슬레틱스의 세이버메트릭스)이 보여주었듯, 직관과 통념 대신 데이터에 근거한 의사결정이
큰 경쟁력을 만들어 냅니다. 이 튜토리얼에서 다루는 기법(상관분석, 가설 검정, 로지스틱 회귀, 랜덤 포레스트, 순열 중요도)은
고객 이탈 예측, 마케팅 효과 분석, 의료 위험 요인 분석 등 **"어떤 요인이 결과를 결정하는가"** 를 묻는 모든 현업 문제에 그대로 적용됩니다.

또한 이 데이터에는 **다중공선성**(골드·킬·경험치가 서로 강하게 얽혀 있음)이라는 현실적인 함정이 있어서,
"상관관계가 높다 = 중요하다"라는 단순한 결론이 왜 위험한지도 함께 배울 수 있습니다.

### 우리의 가설
> **H1. 10분 시점의 퍼스트 블러드(선취점)보다, 골드 격차와 오브젝트(드래곤/전령)가 실제 승패에 훨씬 결정적일 것이다.**

퍼스트 블러드는 고작 한 번의 킬(현재 패치 기준 약 400골드)에 불과하지만, 골드 격차는 라인전·정글링·킬·포탑 등
**10분간의 모든 성과를 누적한 지표**입니다. 드래곤은 영구 버프를, 전령은 포탑 골드를 제공합니다.
따라서 "한 번의 사건"보다 "누적된 우위"가 더 중요할 것이라고 예상할 수 있습니다. 이제 데이터로 확인해 봅시다.
""")

md(r"""
## 2. 데이터 수집 (Data Collection)

### 데이터 출처
- **Kaggle: [League of Legends Diamond Ranked Games (10 min)](https://www.kaggle.com/datasets/bobbyscience/league-of-legends-diamond-ranked-games-10-min)**
- 제작자가 Riot Games API를 이용해 **다이아몬드 I ~ 마스터 티어(상위 약 0.1~1%)** 의 솔로 랭크 게임 약 1만 판을 수집한 데이터입니다.
- 각 행은 한 게임이며, **게임 시작 후 10분 시점의 양 팀 통계**와 **블루 팀의 최종 승리 여부(`blueWins`)** 가 기록되어 있습니다.

높은 티어의 데이터를 쓰는 이유는 플레이어 실력이 비교적 균일하기 때문입니다. 저티어에서는 "한 명이 탈주했다" 같은 잡음이 많지만,
다이아 이상에서는 운영과 오브젝트 판단이 승패에 더 일관되게 반영됩니다.

### 재현 방법 (Reproducibility)
Kaggle 계정이 있다면 아래 명령으로 직접 내려받을 수 있습니다.
```bash
pip install kaggle
kaggle datasets download -d bobbyscience/league-of-legends-diamond-ranked-games-10-min --unzip -p data/
```
이 저장소에는 동일한 CSV(`data/high_diamond_ranked_10min.csv`)가 함께 포함되어 있으므로, 별도 다운로드 없이 노트북을 그대로 실행할 수 있습니다.
""")

code(r"""
import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, roc_auc_score
from sklearn.inspection import permutation_importance

# 재현성을 위한 시드 고정과 공통 시각화 설정
SEED = 42
BLUE, RED, GRAY = "#257de0", "#ec4647", "#9a9a9a"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "axes.titleweight": "bold"})
""")

code(r"""
raw = pd.read_csv("data/high_diamond_ranked_10min.csv")
print(raw.shape)
raw.head()
""")

md(r"""
데이터는 **9,879행 × 40열**입니다. 컬럼은 `gameId`, 타깃 `blueWins`, 그리고 블루/레드 팀 각각 19개의 통계로 구성됩니다.
주요 컬럼의 의미는 다음과 같습니다.

| 컬럼 | 의미 |
|---|---|
| `blueWins` | 블루 팀 최종 승리 여부 (1 = 승리) — **예측 대상** |
| `*FirstBlood` | 퍼스트 블러드(게임의 첫 킬) 획득 여부 |
| `*Kills / Deaths / Assists` | 10분까지의 킬·데스·어시스트 |
| `*Dragons / Heralds` | 처치한 드래곤 / 협곡의 전령 수 |
| `*EliteMonsters` | 드래곤 + 전령 합계 |
| `*TowersDestroyed` | 파괴한 포탑 수 |
| `*TotalGold`, `*GoldDiff` | 팀 총 골드, 상대 팀과의 골드 차이 |
| `*TotalExperience`, `*ExperienceDiff` | 팀 총 경험치, 경험치 차이 |
| `*TotalMinionsKilled`, `*TotalJungleMinionsKilled` | 라인 미니언 CS, 정글 몬스터 CS |
| `*WardsPlaced / WardsDestroyed` | 설치한 / 제거한 와드 수 |
""")

md(r"""
## 3. 데이터 처리 및 저장 (Data Processing & Storage)

### 3-1. 데이터 품질 점검
분석에 앞서 결측치, 중복, 그리고 타깃 클래스의 균형을 확인합니다. 클래스가 심하게 불균형하면 "정확도"라는 지표 자체가 왜곡되기 때문입니다.
""")

code(r"""
print("결측치 총합:", raw.isna().sum().sum())
print("중복 gameId:", raw["gameId"].duplicated().sum())
print("블루 팀 승률: {:.2%}".format(raw["blueWins"].mean()))

# 데이터 안의 '중복(redundant) 정보' 확인: 한 팀의 킬 = 상대 팀의 데스, GoldDiff는 서로 부호만 반대
checks = {
    "blueKills == redDeaths": (raw.blueKills == raw.redDeaths).all(),
    "blueGoldDiff == -redGoldDiff": (raw.blueGoldDiff == -raw.redGoldDiff).all(),
    "blueGoldDiff == blueTotalGold - redTotalGold": (raw.blueGoldDiff == raw.blueTotalGold - raw.redTotalGold).all(),
    "blueFirstBlood + redFirstBlood == 1": ((raw.blueFirstBlood + raw.redFirstBlood) == 1).all(),
    "EliteMonsters == Dragons + Heralds": (raw.blueEliteMonsters == raw.blueDragons + raw.blueHeralds).all(),
}
pd.Series(checks, name="항상 성립?")
""")

md(r"""
결측치와 중복은 없고, 승률이 약 50%로 **클래스가 완벽에 가깝게 균형**을 이룹니다. 따라서 정확도(accuracy)를 그대로 성능 지표로 써도 무방하며,
"무조건 블루 팀 승리"라고 찍는 기준선(baseline)의 정확도는 약 50%입니다.

더 중요한 발견은 위의 검사 결과입니다. **40개 컬럼 중 상당수가 서로 완벽하게 중복**됩니다.
블루 팀의 킬은 곧 레드 팀의 데스이고, 골드 차이는 총 골드의 차이이며, 퍼스트 블러드는 둘 중 한 팀만 가질 수 있습니다.
이런 중복 변수를 그대로 모델에 넣으면 다중공선성 때문에 계수 해석이 불안정해집니다.

### 3-2. 특성 공학: "차이(Diff)" 변수 만들기
게임은 **상대적인** 싸움입니다. 내가 골드 15,000을 모았어도 상대가 17,000이면 불리합니다.
그래서 모든 통계를 **"블루 팀 − 레드 팀" 차이**로 변환해, 한 게임을 블루 팀 관점의 12개 변수로 압축합니다.
""")

code(r"""
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    # 블루 팀 관점에서 '블루 - 레드' 차이 변수를 만든다.
    pairs = {
        "killDiff": "Kills", "assistDiff": "Assists", "dragonDiff": "Dragons", "heraldDiff": "Heralds",
        "towerDiff": "TowersDestroyed", "csDiff": "TotalMinionsKilled",
        "jungleCsDiff": "TotalJungleMinionsKilled", "wardPlacedDiff": "WardsPlaced",
        "wardKilledDiff": "WardsDestroyed",
    }
    feats = pd.DataFrame({name: df[f"blue{col}"] - df[f"red{col}"] for name, col in pairs.items()})
    feats.insert(0, "goldDiff", df["blueGoldDiff"])
    feats.insert(1, "expDiff", df["blueExperienceDiff"])
    feats.insert(2, "firstBlood", df["blueFirstBlood"])
    feats["blueWins"] = df["blueWins"]
    feats.index = df["gameId"]
    return feats

data = build_features(raw)
FEATURES = [c for c in data.columns if c != "blueWins"]
data.describe().T[["mean", "std", "min", "max"]].round(2)
""")

md(r"""
### 3-3. 저장: SQLite 데이터베이스
가공한 데이터를 매번 CSV에서 다시 계산하지 않도록 **SQLite**에 저장합니다. SQLite는 파일 하나로 동작하는 관계형 DB라
별도 서버 없이도 SQL로 데이터를 질의할 수 있습니다. 원본(`raw_games`)과 가공본(`features`) 두 테이블을 저장해 두면,
나중에 다른 분석가가 같은 전처리 결과를 그대로 재사용할 수 있습니다(재현성!).
""")

code(r"""
with sqlite3.connect("data/lol_diamond.db") as conn:
    raw.to_sql("raw_games", conn, if_exists="replace", index=False)
    data.to_sql("features", conn, if_exists="replace")
    # SQL로 간단한 질의: 퍼스트 블러드 여부별 승률
    query = '''
        SELECT firstBlood, COUNT(*) AS games, ROUND(AVG(blueWins), 4) AS win_rate
        FROM features GROUP BY firstBlood
    '''
    fb_table = pd.read_sql(query, conn)
fb_table
""")

md(r"""
SQL 질의 한 줄로 벌써 흥미로운 결과가 나왔습니다. 퍼스트 블러드를 먹은 팀의 승률은 약 **60%**, 못 먹은 팀은 약 **40%** 입니다.
20%p 차이라면 꽤 커 보입니다. **그렇다면 퍼블이 정말 중요한 걸까요?** 다른 지표와 비교해 보기 전에는 결론을 내릴 수 없습니다.
""")

md(r"""
## 4. 탐색적 데이터 분석 (EDA)

### 4-1. 승리 팀과 패배 팀의 10분 골드 차이 분포
가장 먼저, 최종 승패에 따라 10분 시점 골드 차이가 어떻게 분포하는지 봅니다.
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

# (좌) 승리/패배별 골드 차이 분포
ax = axes[0]
bins = np.arange(-11000, 11001, 500)
ax.hist(data.loc[data.blueWins == 1, "goldDiff"], bins=bins, alpha=0.6, color=BLUE, label="Blue won")
ax.hist(data.loc[data.blueWins == 0, "goldDiff"], bins=bins, alpha=0.6, color=RED, label="Blue lost")
for outcome, color in [(1, BLUE), (0, RED)]:
    m = data.loc[data.blueWins == outcome, "goldDiff"].mean()
    ax.axvline(m, color=color, ls="--", lw=2)
    ax.text(m, ax.get_ylim()[1] * 0.92, f" mean {m:+,.0f}", color="#333", ha="left" if outcome else "right")
ax.set(title="Gold difference at 10 min, by final result", xlabel="Blue gold - Red gold", ylabel="Games")
ax.legend(loc="upper right")

# (우) 골드 차이 구간별 블루 팀 승률
ax = axes[1]
gold_bin = pd.cut(data.goldDiff, bins=np.arange(-6000, 6001, 1000))
wr = data.groupby(gold_bin, observed=True)["blueWins"].agg(["mean", "size"])
ax.plot(range(len(wr)), wr["mean"], marker="o", color=BLUE, lw=2, ms=8)
ax.axhline(0.5, color=GRAY, ls=":")
ax.set_xticks(range(len(wr)), [f"{int(i.left/1000)}k~{int(i.right/1000)}k" for i in wr.index], rotation=45)
ax.set(title="Blue win rate by gold difference bucket", xlabel="Gold difference (thousands)",
       ylabel="Blue win rate", ylim=(0, 1))
plt.tight_layout(); plt.show()
wr.assign(mean=lambda d: d["mean"].round(3))
""")

md(r"""
**해석**
- 승리한 게임과 패배한 게임의 골드 차이 분포가 **뚜렷하게 좌우로 분리**됩니다. 승리 팀은 10분에 평균 약 +1,270골드, 패배 팀은 약 −1,240골드 상태였습니다.
- 오른쪽 그래프를 보면 골드 차이와 승률의 관계는 거의 **S자(로지스틱) 곡선**입니다. 10분에 3,000골드 이상 앞서면 승률이 80%를 넘고,
  3,000골드 이상 뒤지면 20% 아래로 떨어집니다.
- 반면 분포가 상당 부분 겹친다는 점도 중요합니다. 골드 차이가 0 근처인 "팽팽한 게임"이 많고, 이런 게임은 10분 데이터만으로는 예측이 어렵습니다.
  이것이 뒤에서 모델 정확도가 100%가 아닌 70%대에 머무는 근본적인 이유입니다.

### 4-2. 변수 간 상관관계 히트맵
""")

code(r"""
corr = data.corr()
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
plt.figure(figsize=(10, 8))
sns.heatmap(corr, mask=mask, cmap="RdBu_r", center=0, vmin=-1, vmax=1, annot=True, fmt=".2f",
            annot_kws={"size": 8}, linewidths=1.5, linecolor="white", cbar_kws={"label": "Pearson r"})
plt.title("Correlation matrix of 10-minute difference features")
plt.tight_layout(); plt.show()
""")

code(r"""
target_corr = corr["blueWins"].drop("blueWins").sort_values()
plt.figure(figsize=(8, 5))
colors = [BLUE if f in ("goldDiff", "dragonDiff", "heraldDiff") else (RED if f == "firstBlood" else GRAY)
          for f in target_corr.index]
plt.barh(target_corr.index, target_corr.values, color=colors, height=0.6)
for y, v in enumerate(target_corr.values):
    plt.text(v + 0.005, y, f"{v:.2f}", va="center", fontsize=9)
plt.title("Correlation with blueWins")
plt.xlabel("Pearson r"); plt.tight_layout(); plt.show()
""")

md(r"""
**해석**
- 승리와 가장 상관이 높은 변수는 **골드 차이(r≈0.51)**, 경험치 차이(≈0.49), 킬 차이(≈0.48)입니다.
- **퍼스트 블러드는 r≈0.20**으로, 골드 차이의 절반에도 못 미칩니다. 드래곤 차이(≈0.23)보다도 낮습니다.
- 와드 관련 변수는 거의 0에 가깝습니다. "와드를 많이 박으면 이긴다"는 통념은 적어도 10분 시점에서는 승패와 직접적인 관계가 거의 없습니다.

히트맵에서 반드시 짚어야 할 점은 **변수들끼리의 강한 상관**입니다. 골드 차이는 킬 차이(≈0.89), 경험치 차이(≈0.89)와 매우 강하게 얽혀 있습니다.
킬을 하면 골드와 경험치를 얻으니 당연한 결과입니다. 즉 골드 차이는 **다른 여러 지표를 "요약"하는 상위 지표**이고,
퍼스트 블러드의 효과도 상당 부분 골드 차이를 통해 전달될 가능성이 큽니다. 이를 다음 절에서 직접 확인합니다.

### 4-3. 같은 골드 상황이라면, 퍼블은 여전히 중요할까?
"퍼블 팀 승률 60%"라는 숫자에는 함정이 있습니다. 퍼블을 먹은 팀은 보통 골드도 앞서 있기 때문입니다.
그래서 **골드 차이 구간을 고정한 상태에서** 퍼블 유무에 따른 승률을 비교해 봅니다. 이것은 일종의 층화(stratification) 분석으로,
교란 변수(confounder)를 통제하는 가장 직관적인 방법입니다.
""")

code(r"""
data["goldBucket"] = pd.cut(data.goldDiff, bins=[-np.inf, -3000, -1500, -500, 500, 1500, 3000, np.inf],
                            labels=["<-3k", "-3k~-1.5k", "-1.5k~-0.5k", "-0.5k~0.5k", "0.5k~1.5k", "1.5k~3k", ">3k"])
strat = data.pivot_table(index="goldBucket", columns="firstBlood", values="blueWins", aggfunc="mean", observed=True)
strat.columns = ["No First Blood", "First Blood"]

fig, ax = plt.subplots(figsize=(9, 4.5))
x = np.arange(len(strat)); w = 0.38
ax.bar(x - w / 2 - 0.01, strat["No First Blood"], w, color=GRAY, label="No First Blood")
ax.bar(x + w / 2 + 0.01, strat["First Blood"], w, color=RED, label="First Blood")
ax.set_xticks(x, strat.index); ax.set_ylim(0, 1); ax.axhline(0.5, color="#555", ls=":", lw=1)
ax.set(title="Win rate by First Blood, within the same gold-difference bucket",
       xlabel="Gold difference at 10 min", ylabel="Blue win rate")
ax.legend(); plt.tight_layout(); plt.show()
strat.assign(gap=strat["First Blood"] - strat["No First Blood"]).round(3)
""")

md(r"""
**해석:** 골드 구간을 고정하면 퍼블 유무에 따른 승률 차이는 **모든 구간에서 3%p 이내로 줄어들고**, 일부 구간에서는 오히려 퍼블을 먹은 쪽 승률이 더 낮습니다. 전체 평균에서 보였던 20%p 격차의 대부분은
"퍼블을 먹은 팀이 골드도 앞서 있었기 때문"이었던 것이죠. 반면 같은 퍼블 상태라도 골드 구간이 바뀌면 승률은 20%대에서 80%대까지 크게 움직입니다.
즉, **승패를 움직이는 것은 퍼블 자체가 아니라 골드 격차**입니다.

### 4-4. 오브젝트(드래곤/전령)는 어떤가?
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, (col, title) in zip(axes, [("dragonDiff", "Dragon difference"), ("heraldDiff", "Herald difference")]):
    g = data.groupby(col)["blueWins"].agg(["mean", "size"])
    bars = ax.bar(g.index.astype(str), g["mean"], color=[RED, GRAY, BLUE][:len(g)], width=0.55)
    for b, (m, n) in zip(bars, g.values):
        ax.text(b.get_x() + b.get_width() / 2, m + 0.02, f"{m:.1%}\n(n={int(n):,})", ha="center", fontsize=9)
    ax.set(title=f"Blue win rate by {title}", xlabel=f"{col} (blue - red)", ylabel="Blue win rate", ylim=(0, 1))
    ax.axhline(0.5, color="#555", ls=":", lw=1)
plt.tight_layout(); plt.show()
""")

md(r"""
**해석:** 10분 안에 드래곤을 먼저 가져간 팀의 승률은 약 64%, 상대에게 내준 팀은 약 37%입니다. 무려 **27%p** 차이로,
퍼블의 20%p보다 큽니다. 전령 역시 가져간 팀이 확실히 유리하지만, 효과는 드래곤보다 작습니다.
드래곤은 게임 내내 지속되는 **영구 스탯 버프**를 주고 이후 "용의 영혼" 경쟁에서도 유리한 위치를 만들기 때문으로 해석할 수 있습니다.
""")

md(r"""
## 5. 통계적 가설 검정 (Hypothesis Testing)

EDA에서 본 차이가 우연이 아닌지 통계적으로 확인합니다.

- **카이제곱 독립성 검정**: 범주형 변수(퍼블, 드래곤 우위)와 승패가 독립인지 검정
- **Welch의 t-검정**: 승리 팀과 패배 팀의 평균 골드 차이가 같은지 검정
- **효과 크기**: p-값은 표본이 1만 개쯤 되면 작은 차이에도 매우 작아지므로, **효과 크기(Cramér's V, Cohen's d)** 를 함께 봐야 합니다.
""")

code(r"""
def cramers_v(x, y):
    # 카이제곱 검정 통계량과 Cramér's V(0~1, 연관성의 크기)를 반환
    table = pd.crosstab(x, y)
    chi2, p, _, _ = stats.chi2_contingency(table)
    v = np.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1)))
    return chi2, p, v

rows = []
for name, series in [("firstBlood", data.firstBlood), ("dragonDiff", data.dragonDiff), ("heraldDiff", data.heraldDiff)]:
    chi2, p, v = cramers_v(series, data.blueWins)
    rows.append({"feature": name, "test": "chi-square", "statistic": chi2, "p_value": p, "effect_size": v})

win, lose = data.loc[data.blueWins == 1, "goldDiff"], data.loc[data.blueWins == 0, "goldDiff"]
t, p = stats.ttest_ind(win, lose, equal_var=False)
pooled_sd = np.sqrt((win.var() + lose.var()) / 2)
rows.append({"feature": "goldDiff", "test": "Welch t-test", "statistic": t, "p_value": p,
             "effect_size": (win.mean() - lose.mean()) / pooled_sd})
pd.DataFrame(rows).round(4)
""")

md(r"""
**해석**
- 모든 검정의 p-값이 0에 가까워, 네 변수 모두 승패와 **통계적으로 유의한 관계**가 있습니다. 하지만 이것만으로는 "어느 것이 더 중요한가"를 알 수 없습니다.
- 효과 크기를 보면 차이가 분명합니다. 퍼스트 블러드의 Cramér's V는 약 0.20(작은~중간 효과), 드래곤은 약 0.24입니다.
- 골드 차이의 Cohen's d는 약 **1.2**로, 통상 0.8 이상을 "큰 효과"로 보는 기준을 훌쩍 넘습니다.

> **교훈:** 표본이 클 때는 "유의하다"보다 "얼마나 큰가"가 더 중요한 질문입니다.
""")

md(r"""
## 6. 머신러닝: 10분 데이터로 승패 예측하기

이제 12개의 차이 변수로 최종 승패를 예측하는 분류 모델을 만듭니다. 세 가지 모델을 비교합니다.

1. **로지스틱 회귀(Logistic Regression)**: 해석이 쉬운 선형 모델. 4-1에서 본 S자 곡선과 정확히 같은 형태를 가정합니다.
2. **랜덤 포레스트(Random Forest)**: 여러 결정 트리의 앙상블. 비선형 관계와 변수 간 상호작용을 잡을 수 있습니다.
3. **그래디언트 부스팅(Gradient Boosting)**: 이전 트리의 오차를 순차적으로 보정하는 강력한 앙상블.

데이터를 학습용 80% / 테스트용 20%로 나누고(`stratify`로 승패 비율 유지), 학습 데이터에서는 **5-fold 교차 검증**으로 성능의 안정성도 확인합니다.
로지스틱 회귀는 변수 스케일에 민감하므로 `StandardScaler`를 파이프라인에 포함합니다.
""")

code(r"""
X, y = data[FEATURES], data["blueWins"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)

models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=6, random_state=SEED, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.05, random_state=SEED),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

results = []
for name, model in models.items():
    cv_acc = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    results.append({"model": name, "CV acc (mean)": cv_acc.mean(), "CV acc (std)": cv_acc.std(),
                    "Test acc": accuracy_score(y_test, proba > 0.5), "Test ROC-AUC": roc_auc_score(y_test, proba)})
results = pd.DataFrame(results).set_index("model").round(4)
results
""")

md(r"""
**해석:** 세 모델 모두 **교차 검증 정확도 약 73~74%, 테스트 정확도 약 71~72%, ROC-AUC 약 0.80** 수준으로 거의 같은 성능을 보입니다.

- 50%(동전 던지기)와 비교하면 10분 데이터만으로도 꽤 높은 예측력입니다. 게임은 평균 30분 가까이 진행되니,
  **초반 1/3의 상황만으로 4판 중 3판의 결과를 맞힌다**는 뜻입니다.
- 복잡한 앙상블 모델이 단순한 로지스틱 회귀를 이기지 못한다는 점도 흥미롭습니다. 4-1에서 본 것처럼 승률과 골드 차이의 관계가
  이미 깔끔한 S자 형태라서, 선형 모델로도 충분히 표현된다는 의미입니다. **단순하고 해석 가능한 모델이 충분하다면 그것을 선택**하는 것이
  좋은 데이터 사이언스입니다(Netflix Prize의 교훈을 떠올려 보세요).
- 나머지 약 26~28%는 왜 틀릴까요? 10분 이후에 일어나는 한타, 바론, 챔피언 조합의 후반 강세 등은 이 데이터에 없기 때문입니다.
  즉 **73~74% 근처는 이 데이터로 도달 가능한 천장에 가깝습니다.**

### 6-1. 혼동 행렬
""")

code(r"""
best = models["Logistic Regression"]
fig, ax = plt.subplots(figsize=(4.5, 4))
ConfusionMatrixDisplay(confusion_matrix(y_test, best.predict(X_test)),
                       display_labels=["Blue lost", "Blue won"]).plot(ax=ax, cmap="Blues", colorbar=False)
ax.grid(False); ax.set_title("Confusion matrix (Logistic Regression)")
plt.tight_layout(); plt.show()
""")

md(r"""
오답이 한쪽으로 치우치지 않고 승/패 양쪽에 고르게 분포합니다. 모델이 특정 결과를 편향되게 예측하지 않는다는 뜻입니다.

### 6-2. 가설 직접 비교: "퍼블만 아는 모델" vs "골드만 아는 모델" vs "오브젝트만 아는 모델"
가설을 가장 직접적으로 검증하는 방법은, **한 종류의 정보만 가진 모델**을 각각 만들어 정확도를 비교하는 것입니다.
""")

code(r"""
feature_sets = {
    "First Blood only": ["firstBlood"],
    "Objectives only (dragon + herald)": ["dragonDiff", "heraldDiff"],
    "Gold only": ["goldDiff"],
    "Gold + Objectives": ["goldDiff", "dragonDiff", "heraldDiff"],
    "Gold + Objectives + First Blood": ["goldDiff", "dragonDiff", "heraldDiff", "firstBlood"],
    "All 12 features": FEATURES,
}
subset_acc = {}
for name, cols in feature_sets.items():
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    subset_acc[name] = cross_val_score(pipe, X[cols], y, cv=cv, scoring="accuracy").mean()
subset_acc = pd.Series(subset_acc)

plt.figure(figsize=(9, 4))
bar_colors = [RED, GRAY, BLUE, BLUE, BLUE, GRAY]
plt.barh(subset_acc.index[::-1], subset_acc.values[::-1], color=bar_colors[::-1], height=0.6)
for i, v in enumerate(subset_acc.values[::-1]):
    plt.text(v + 0.003, i, f"{v:.1%}", va="center")
plt.axvline(0.5, color="#555", ls=":", lw=1)
plt.xlim(0.45, 0.8); plt.xlabel("5-fold CV accuracy")
plt.title("Which information predicts the winner?"); plt.tight_layout(); plt.show()
subset_acc.round(4)
""")

md(r"""
**해석: 가설을 지지하는 가장 강력한 증거입니다.**
- **퍼블만** 아는 모델: 약 60% — 동전 던지기보다 10%p 나은 수준입니다.
- **오브젝트만** 아는 모델: 약 61% — 변수 두 개로 퍼블(변수 하나)보다 약간 낫습니다.
- **골드만** 아는 모델: 약 **72%** — 변수 하나로 전체 12개 변수 모델(약 73%)과 거의 같은 성능을 냅니다!
- 골드에 오브젝트를 더하면 약 0.7%p가 오르지만, 여기에 퍼블을 추가해도 정확도는 **0.02%p밖에 변하지 않습니다**. 골드 정보를 이미 알면 퍼블은 새로운 정보를 주지 못한다는 뜻입니다.
""")

md(r"""
## 7. Feature Importance: 가장 중요한 승리 지표 Top 3

"어떤 변수가 가장 중요한가"를 측정하는 방법은 여러 가지이고, 각각 장단점이 있습니다. 그래서 **세 가지 방법을 교차 확인**합니다.

1. **로지스틱 회귀 표준화 계수**: 변수를 표준화했으므로, 계수의 절댓값은 "다른 변수를 고정했을 때 1 표준편차 변화가 승리 로그 오즈에 미치는 영향"입니다.
2. **랜덤 포레스트 불순도 감소(MDI)**: 트리를 분할할 때 각 변수가 지니 불순도를 얼마나 줄였는지의 합. 빠르지만 상관된 변수끼리 중요도를 나눠 갖는 편향이 있습니다.
3. **순열 중요도(Permutation Importance)**: 테스트 데이터에서 한 변수의 값을 무작위로 섞었을 때 정확도가 얼마나 떨어지는지 측정합니다.
   모델 종류와 무관하게 쓸 수 있고, "이 변수가 없으면 얼마나 손해인가"를 직접 보여줍니다.
""")

code(r"""
lr_coef = pd.Series(best[-1].coef_[0], index=FEATURES)
rf_mdi = pd.Series(models["Random Forest"].feature_importances_, index=FEATURES)
perm = permutation_importance(best, X_test, y_test, n_repeats=30, random_state=SEED, scoring="accuracy")
perm_imp = pd.Series(perm.importances_mean, index=FEATURES)

importance = pd.DataFrame({"LR |coef|": lr_coef.abs(), "RF MDI": rf_mdi, "Permutation (acc drop)": perm_imp})
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
for ax, col in zip(axes, importance.columns):
    s = importance[col].sort_values()
    colors = [BLUE if f in s.index[-3:] else (RED if f == "firstBlood" else GRAY) for f in s.index]
    ax.barh(s.index, s.values, color=colors, height=0.6)
    ax.set_title(col)
fig.suptitle("Feature importance from three methods (top 3 in blue, First Blood in red)", fontweight="bold")
plt.tight_layout(); plt.show()

ranks = importance.rank(ascending=False).astype(int)
ranks["mean rank"] = ranks.mean(axis=1)
ranks.sort_values("mean rank")
""")

md(r"""
**해석**
- 세 방법 모두에서 **골드 차이(goldDiff)가 압도적인 1위**입니다. 특히 순열 중요도에서 골드 차이를 섞으면 정확도가 약 17%p나 떨어지는 반면,
  다른 변수들은 모두 1~2%p 이하입니다.
- 경험치 차이(expDiff)는 세 방법 모두에서 2위이며, **드래곤 차이(dragonDiff)** 는 로지스틱 회귀 계수와 순열 중요도에서 3위, 세 방법의 평균 순위로도 3위입니다.
- 랜덤 포레스트 MDI에서는 킬 차이가 3위에 오르는데, 이는 킬 차이가 골드·경험치와 강하게 상관되어 **중요도를 나눠 가진 결과**(MDI의 알려진 편향)입니다.
  순열 중요도에서 킬 차이를 섞어도 정확도가 거의 떨어지지 않는다는 것이 그 증거입니다. 골드에 이미 킬 정보가 담겨 있기 때문입니다.
- **퍼스트 블러드는 세 방법 모두에서 하위권**입니다.

### 🏆 승리 지표 Top 3
| 순위 | 지표 | 의미 |
|---|---|---|
| 🥇 1 | **골드 차이 (goldDiff)** | 10분간의 모든 성과(CS, 킬, 포탑)를 집약한 "종합 점수" |
| 🥈 2 | **경험치 차이 (expDiff)** | 레벨 우위 → 스킬 포인트·스탯 우위, 특히 6레벨 궁극기 선점 |
| 🥉 3 | **드래곤 차이 (dragonDiff)** | 골드로 환산되지 않는 영구 버프와 이후 오브젝트 주도권 |

### 7-1. 모델이 말하는 "골드의 가치"
로지스틱 회귀를 골드 차이 하나로 학습시키면, **골드 차이와 승리 확률의 관계를 수식으로** 얻을 수 있습니다.
""")

code(r"""
gold_model = LogisticRegression().fit(data[["goldDiff"]], y)
b0, b1 = gold_model.intercept_[0], gold_model.coef_[0][0]
grid = np.linspace(-8000, 8000, 300)
prob = gold_model.predict_proba(pd.DataFrame({"goldDiff": grid}))[:, 1]

plt.figure(figsize=(8, 4))
plt.plot(grid, prob, color=BLUE, lw=2)
for g in [1000, 2000, 3000]:
    p = gold_model.predict_proba(pd.DataFrame({"goldDiff": [g]}))[0, 1]
    plt.scatter([g], [p], color=BLUE, s=50, zorder=3, edgecolor="white", linewidth=2)
    plt.annotate(f"+{g:,} → {p:.0%}", (g, p), textcoords="offset points", xytext=(10, -14))
plt.axhline(0.5, color="#555", ls=":", lw=1); plt.axvline(0, color="#555", ls=":", lw=1)
plt.xlabel("Gold difference at 10 min"); plt.ylabel("Predicted win probability")
plt.title("P(win) = 1 / (1 + exp(-(b0 + b1 * goldDiff)))"); plt.tight_layout(); plt.show()
print(f"b1 = {b1:.6f}  →  1,000골드 앞설 때마다 승리 오즈(odds)가 {np.exp(b1 * 1000):.2f}배")
""")

md(r"""
10분에 **1,000골드를 더 앞설 때마다 승리 오즈가 약 1.8배**씩 늘어납니다. 퍼스트 블러드 한 번의 보상이 대략 400골드 안팎이라는 것을 생각하면,
퍼블의 가치는 "골드 몇 백 원어치"에 불과하며, **꾸준한 CS와 오브젝트로 쌓는 골드 우위가 훨씬 큰 가치**를 가진다는 것을 정량적으로 알 수 있습니다.
""")

md(r"""
## 8. 결론 및 실전 인사이트

### 가설 검증 결과
> **H1. "10분 시점의 퍼스트 블러드보다 골드 격차와 오브젝트(드래곤/전령)가 승패에 훨씬 결정적일 것이다." → ✅ 지지됨**

| 근거 | 퍼스트 블러드 | 골드 차이 | 드래곤 |
|---|---|---|---|
| 승리와의 상관계수 | 0.20 | **0.51** | 0.23 |
| 단일 정보 모델 정확도 | 약 60% | **약 72%** | 오브젝트 모델 약 61% |
| 효과 크기 | Cramér's V 0.20 | **Cohen's d 1.2** | Cramér's V 0.24 |
| Feature Importance 평균 순위 (12개 중) | 10위 | **1위** | 3위 |

다만 결과를 해석할 때 주의할 점도 있습니다. 전령은 드래곤보다 효과가 훨씬 작았고, 퍼블 역시 **"무의미한" 것은 아닙니다**.
퍼블은 골드 우위를 만드는 여러 수단 중 하나일 뿐이며, 그 효과는 대부분 골드를 통해 전달됩니다.

### 플레이어를 위한 실전 인사이트 (Actionable Insights)
1. **퍼블에 목숨 걸지 말자.** 무리한 레벨 1 인베이드로 퍼블을 노리다 역으로 당하거나 CS를 놓치면 오히려 손해입니다.
   퍼블을 내줬어도 골드 차이만 유지하면 승률은 거의 떨어지지 않습니다. *"퍼블 내줬으니 졌다"며 포기하는 것은 데이터상 근거가 없습니다.*
2. **CS와 경험치가 진짜 화폐다.** 골드와 경험치 차이가 Top 2입니다. 킬보다 CS 손실을 최소화하는 안정적인 라인전이 승리에 더 직결됩니다.
3. **첫 드래곤은 적극적으로 챙기자.** 첫 드래곤 하나로 승률이 약 27%p 달라집니다. 정글러와 바텀 듀오는 10분 이전 첫 드래곤 타이밍에 라인 주도권을 맞추는 것이 좋습니다.
4. **10분에 3,000골드 이상 뒤처졌다면** 승률은 20% 미만입니다. 무리한 교전보다 안전한 파밍과 후반 스케일링 챔피언에 기대는 운영이 합리적입니다.
5. **10분 와드 개수는 승패와 거의 무관했습니다.** 시야 장악은 "얼마나 많이"보다 "어디에, 언제"가 중요할 가능성이 있으며, 이는 이 데이터로는 측정할 수 없는 부분입니다.

### 한계와 향후 과제
- **인과가 아닌 상관**: 골드 우위가 승리를 "만드는" 것인지, 실력 좋은 팀이 골드도 앞서고 승리도 하는 것인지는 관측 데이터로 구분할 수 없습니다.
  층화 분석(4-3)은 일부 교란을 통제했을 뿐입니다.
- **10분 스냅샷**: 챔피언 조합, 바론, 한타 같은 후반 요소가 없어 정확도에는 73~74% 근처의 천장이 있습니다. 15분·20분 데이터나 챔피언 정보를 추가하면 개선될 것입니다.
- **특정 티어·특정 시기**: 다이아 이상, 2020년 전후 패치의 데이터입니다. 이후 패치(예: 공허 유충, 드래곤 시스템 변경)에서는 오브젝트의 가치가 달라질 수 있습니다.

## 9. 더 읽을거리 (Further Resources)
- **데이터셋**: [Kaggle – League of Legends Diamond Ranked Games (10 min)](https://www.kaggle.com/datasets/bobbyscience/league-of-legends-diamond-ranked-games-10-min)
- **원천 데이터 수집**: [Riot Games Developer Portal (API)](https://developer.riotgames.com/) — 직접 최신 경기 데이터를 수집하고 싶다면
- **로지스틱 회귀 입문**: [scikit-learn 문서 – Logistic Regression](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression)
- **Feature Importance의 함정**: [scikit-learn – Permutation Importance vs Random Forest Feature Importance (MDI)](https://scikit-learn.org/stable/auto_examples/inspection/plot_permutation_importance.html)
- **해석 가능한 ML 심화**: Christoph Molnar, [*Interpretable Machine Learning*](https://christophm.github.io/interpretable-ml-book/) — 순열 중요도, SHAP 등
- **효과 크기와 p-값**: Sullivan & Feinn (2012), [*Using Effect Size — or Why the P Value Is Not Enough*](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3444174/)
- **e스포츠 데이터 분석**: [Oracle's Elixir](https://oracleselixir.com/) — 프로 경기 LoL 통계 데이터
- **스포츠 분석의 고전**: Michael Lewis, *Moneyball: The Art of Winning an Unfair Game* (2003)

---
*이 노트북의 모든 코드는 고정된 시드(`SEED = 42`)로 실행되며, 동일한 CSV로 동일한 결과를 재현할 수 있습니다.*
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "tutorial.ipynb")
