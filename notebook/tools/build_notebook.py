# 노트북 생성기: 셀 내용을 여기서 관리하고 nbformat으로 .ipynb를 만든다.
import nbformat as nbf
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / '14조_주조검사_분석.ipynb'
cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip()))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip()))

md('''
# 14조 Final, 검사 여력 10%, 어떤 shot부터 검사할까
- 판정 규칙: `00_문제정의_판정규칙.md` (2026-12-02 11:43 고정). 이 노트북은 그 규칙대로만 계산한다.
- 원자료: KAMP 「알루미늄 주조 파라미터 및 센서 제조AI데이터셋」((주)코넥-큐빅테크, 2025-03-26 등록), 다운로드 2026-12-01. **수정하지 않는다.**
- 셀 첫 줄의 `# cX-YY`가 셀 ID다. 정제 로그, 슬라이드 수치는 이 ID로 추적한다.
- 처음부터 끝까지 다시 실행해 결과가 같아야 한다(난수 고정).
''')

code(r'''
# c0-01 환경과 경로
import json, platform, warnings
from pathlib import Path
import numpy as np, pandas as pd, sklearn
import matplotlib.pyplot as plt
from IPython.display import display
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score, accuracy_score
from sklearn.model_selection import train_test_split
warnings.filterwarnings('ignore')

ROOT = Path.cwd().parent if Path.cwd().name == 'notebook' else Path.cwd()
RAW = ROOT / 'data' / 'raw' / '제조AI데이터셋_(주)코넥.csv'
PROC = ROOT / 'data' / 'processed'; PROC.mkdir(parents=True, exist_ok=True)
FIG = ROOT / 'notebook' / 'figures'; FIG.mkdir(parents=True, exist_ok=True)
SEED = 0
plt.rcParams.update({'font.family': 'Malgun Gothic', 'axes.unicode_minus': False, 'font.size': 11,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#999999',
                     'axes.labelcolor': '#191919', 'xtick.color': '#666666', 'ytick.color': '#666666'})
C_MODEL, C_RULE, C_RAND, C_TEXT, C_SUB = '#257de0', '#f47230', '#999999', '#191919', '#666666'
OUT = {'run_at': pd.Timestamp.now(tz='Asia/Seoul').strftime('%Y-%m-%d %H:%M'),
       'versions': {'python': platform.python_version(), 'pandas': pd.__version__, 'sklearn': sklearn.__version__},
       'source': '팀 계산, KAMP 알루미늄 주조 파라미터 및 센서 제조AI데이터셋'}
print(OUT)
''')

md("""## 0. 실행 준비
Colab에서는 아래 셀을 실행할 때 [파일 선택] 버튼이 나온다. KAMP에서 받은 원자료 CSV 파일 하나를 고른다. 내 컴퓨터에서 실행할 때는 그대로 넘어간다.""")
code(r"""
# c0-02 Colab 준비: 한글 글꼴, CatBoost, 원자료 업로드 (내 컴퓨터에서는 건너뜀)
import sys, subprocess
if 'google.colab' in sys.modules:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'catboost'], check=True)
    subprocess.run('apt-get -qq update && apt-get -qq install -y fonts-nanum', shell=True, check=True)
    import matplotlib.font_manager as fm
    fm.fontManager.addfont('/usr/share/fonts/truetype/nanum/NanumGothic.ttf')
    plt.rcParams['font.family'] = 'NanumGothic'
    if not RAW.exists():
        from google.colab import files
        up = files.upload()
        assert len(up) == 1, 'CSV 파일 하나만 선택하세요'
        RAW.parent.mkdir(parents=True, exist_ok=True)
        RAW.write_bytes(next(iter(up.values())))
assert RAW.exists(), f'원자료가 없습니다: {RAW}'
print('원자료 확인 완료', f'{RAW.stat().st_size / 1e6:.1f} MB')
""")

md('## 1. 탐색: 원본 구조와 첫인상 (정제 전, 읽기 전용)')
code(r'''
# c1-01 원본 읽기
raw = pd.read_csv(RAW, encoding='cp949')
TARGET = '불량여부'
FEATS = [c for c in raw.columns if c not in ('Unnamed: 0', TARGET)]
print(raw.shape, len(FEATS))
print(raw[TARGET].value_counts().sort_index().to_dict())
assert raw.shape == (87288, 19) and len(FEATS) == 17
assert raw[TARGET].value_counts().to_dict() == {0: 43644, 1: 43644}
OUT.update(n_raw=len(raw), n_cols=raw.shape[1], n_def_raw=int(raw[TARGET].sum()))
''')

code(r'''
# c1-02 품질 6대 기준 진단 (값은 바꾸지 않음)
q = {}
q['완전성: 결측 셀'] = int(raw.isna().sum().sum())
q['유일성: 완전 중복 행(행번호 제외)'] = int(raw.drop(columns='Unnamed: 0').duplicated().sum())
q['유효성: 숫자형이 아닌 공정 변수'] = int(sum(not pd.api.types.is_numeric_dtype(raw[c]) for c in FEATS))
q['유효성: 목표 변수 0/1 외 값'] = int((~raw[TARGET].isin([0, 1])).sum())
q['정확성: 음수 값 셀'] = int((raw[FEATS] < 0).sum().sum())
q['정확성: 습도 100 초과'] = int((raw['대기습도'] > 100).sum())
q['일관성: 행번호 비연속 개수'] = int((raw['Unnamed: 0'].diff().dropna() != 1).sum())
q['일관성: 컬럼명 앞뒤 공백'] = int(sum(c != c.strip() for c in raw.columns))
q['적시성: 시간, 로트 열'] = '없음 (행 순서=생산 순서 가정)'
for k, v in q.items(): print(f'{k:30s} {v}')
OUT['quality'] = q
desc = raw[FEATS].describe().T[['min', 'max']]
desc
''')

code(r'''
# c1-03 이상 징후: 합성(증강) 추정 행 표시: 소수 자릿수가 원래 기록 단위보다 긴 값
def n_dec(s):
    return s.map(lambda v: len(repr(float(v)).split('.')[1]) if '.' in repr(float(v)) else 0)
DEC_LIMIT = {'주조압력(MPa)': 1, '싸이클타임(sec)': 1, '스프레이(sec)': 1, '에어압력': 3, '냉각수온도': 3,
             '냉각수압력': 3, '대기온도': 3, '대기습도': 3, '저속속도(m/s)': 2, '고속속도(m/s)': 2}
long_dec = pd.DataFrame({c: n_dec(raw[c]) > k for c, k in DEC_LIMIT.items()})
syn = long_dec.any(axis=1)
# 마지막 불량 연속 구간 시작점
run_id = (raw[TARGET] != raw[TARGET].shift()).cumsum()
last_run_start = int(raw.index[run_id == run_id.iloc[-1]].min())
print('합성 추정 행', int(syn.sum()), '| 마지막 불량 연속 구간 시작 행', last_run_start)
print('경계 앞 합성 표시', int(syn.iloc[:last_run_start].sum()), '| 경계 뒤 합성 표시 비율', round(syn.iloc[last_run_start:].mean(), 4))
assert last_run_start == 48421 and int(syn.sum()) == 38867 and int(syn.iloc[:last_run_start].sum()) == 0
OUT.update(syn_n=int(syn.sum()), scope_n=last_run_start)
''')

code(r'''
# c1-04 정제 전 1차 집계 + 행 순서 = 생산 순서 근거 (원본 추정 구간)
head = raw.iloc[:last_run_start]
y0 = head[TARGET]
runs = head.groupby((y0 != y0.shift()).cumsum())[TARGET].agg(['first', 'size'])
def_runs = runs[runs['first'] == 1]['size']
rng = np.random.default_rng(SEED)
ys = pd.Series(rng.permutation(y0.values))
shuf_runs = int((ys.groupby((ys != ys.shift()).cumsum()).first() == 1).sum())
ac = {c: round(head[c].autocorr(), 3) for c in ['대기온도', '냉각수온도', '주조압력(MPa)', '보온로(℃)', '싸이클타임(sec)']}
temp_blocks = head.groupby(np.arange(len(head)) // 2000)['대기온도'].mean().round(1).tolist()
print('불량', int(y0.sum()), f'({y0.mean():.1%})', '| 불량 덩어리', len(def_runs), '최장', int(def_runs.max()), '| 섞으면', shuf_runs)
print('자기상관', ac); print('대기온도 2000행 평균', temp_blocks[0], '→', temp_blocks[-1])
OUT.update(scope_def=int(y0.sum()), scope_rate=round(float(y0.mean()), 4), def_runs=len(def_runs),
           def_run_max=int(def_runs.max()), def_runs_shuffled=shuf_runs, autocorr=ac,
           temp_first=temp_blocks[0], temp_last=temp_blocks[-1])
''')

md('## 2. 정제 (원본 행은 지우지 않고 표시 열만 붙인다)')
code(r'''
# c2-01 표시(flag) 열 추가 → 분석 표본 확정
df = raw.copy()
df.columns = [c.strip() for c in df.columns]
df['syn'] = syn.values
df['in_scope'] = df.index < last_run_start
n = int(df['in_scope'].sum())
assert n == 48421 and int(df.loc[df.in_scope, TARGET].sum()) == 4777 and not df.loc[df.in_scope, 'syn'].any()
d = df[df.in_scope].reset_index(drop=True)
X, y = d[FEATS], d[TARGET].values

def split_at(f):
    c = int(n * f); return np.arange(c), np.arange(c, n)
tr, te = split_at(0.7)
print('표본', n, '| 학습', len(tr), '불량', int(y[tr].sum()), '| 평가', len(te), '불량', int(y[te].sum()), f'({y[te].mean():.1%})')
track = pd.DataFrame({
    '① 원본 전체': [len(df), int(df[TARGET].sum())],
    '② 합성 추정 제외(분석 표본)': [n, int(y.sum())],
    '③ 학습 구간(앞 70%)': [len(tr), int(y[tr].sum())],
    '③ 평가 구간(뒤 30%)': [len(te), int(y[te].sum())]}, index=['행 수', '불량'])
track.to_csv(PROC / 'cleaning_track.csv', encoding='utf-8-sig')
df[['Unnamed: 0', 'syn', 'in_scope']].to_csv(PROC / 'row_flags.csv', index=False, encoding='utf-8-sig')
OUT.update(n_train=len(tr), n_test=len(te), def_train=int(y[tr].sum()), def_test=int(y[te].sum()),
           test_rate=round(float(y[te].mean()), 4))
track
''')

md("""## 2-1. EDA: 데이터를 눈으로 이해하기
- 2026-12-03에 추가했다. 본 결과를 본 뒤에 추가한 설명용 탐색이며, 모델과 판정은 바꾸지 않았다.
- 정상과 불량의 비교는 **학습 구간(앞 70%)** 에서만 했다. 평가 구간은 불량여부를 쓰지 않고 공정값만 비교했다.
- 여기서 보이는 차이는 함께 나타난 것이며 원인이 아니다.""")
code(r"""
# c2-02 기술통계: 정상과 불량의 평균 비교
eda = d.iloc[tr]; good, bad = eda[eda[TARGET] == 0], eda[eda[TARGET] == 1]
stat = eda[FEATS].describe().T[['mean', 'std', 'min', '25%', '50%', '75%', 'max']]
stat.columns = ['평균', '표준편차', '최소', '25%', '중앙값', '75%', '최대']
stat['정상 평균'] = good[FEATS].mean(); stat['불량 평균'] = bad[FEATS].mean()
pooled = np.sqrt((good[FEATS].var() + bad[FEATS].var()) / 2)
stat['차이(표준화)'] = (stat['불량 평균'] - stat['정상 평균']) / pooled
stat = stat.loc[stat['차이(표준화)'].abs().sort_values(ascending=False).index]
stat.round(3).to_csv(PROC / 'eda_describe.csv', encoding='utf-8-sig')
print('표준화 차이: 0이면 평균이 같음, 절댓값이 클수록 정상과 불량의 평균이 많이 다름')
OUT['eda_diff'] = [{'변수': k, '정상 평균': round(float(r['정상 평균']), 3), '불량 평균': round(float(r['불량 평균']), 3), '표준화 차이': round(float(r['차이(표준화)']), 2)} for k, r in stat.head(6).iterrows()]
stat.round(2)
""")
code(r"""
# c2-03 변수별 분포: 정상과 불량 겹쳐 보기
fig, axes = plt.subplots(5, 4, figsize=(14, 14)); axes = axes.ravel()
for ax, c in zip(axes, stat.index):
    lo, hi = eda[c].quantile([.005, .995]); bins = np.linspace(lo, hi, 31)
    for g, col, lab in ((good, C_MODEL, '정상'), (bad, C_RULE, '불량 판정')):
        ax.hist(g[c].clip(lo, hi), bins=bins, weights=np.ones(len(g)) / len(g) * 100, histtype='stepfilled', alpha=.35, color=col)
        ax.hist(g[c].clip(lo, hi), bins=bins, weights=np.ones(len(g)) / len(g) * 100, histtype='step', lw=1.5, color=col, label=lab)
    ax.set_title(f"{c}  (차이 {stat.loc[c, '차이(표준화)']:+.2f})", fontsize=10.5, loc='left'); ax.tick_params(labelsize=8)
for ax in axes[len(FEATS):]: ax.axis('off')
for i in range(0, 17, 4): axes[i].set_ylabel('비율 (%)')
h, l = axes[0].get_legend_handles_labels(); axes[17].legend(h, l, frameon=False, loc='center', fontsize=13)
fig.suptitle('불량 판정은 여러 공정값에서 정상과 다른 뭉치를 이룬다', x=.01, ha='left', fontsize=15)
fig.text(.01, .005, f'읽는 법: 주황만 따로 솟은 곳이 정상과 다른 값에서 나온 불량 판정이다. 겹친 곳은 그 변수만으로 구분하기 어렵다. 정상 {len(good):,}개, 불량 판정 {len(bad):,}개. 양끝 0.5%는 끝 칸에 모아 표시. 팀 계산, KAMP 원자료', fontsize=9, color=C_SUB)
fig.tight_layout(rect=(0, .02, 1, .975)); fig.savefig(FIG / 'fig_eda1_dist.png', dpi=150); display(fig); plt.close(fig)
""")
code(r"""
# c2-04 변수 사이의 상관: 함께 움직이는 변수 찾기
from matplotlib.colors import LinearSegmentedColormap
cor = eda[FEATS].corr()
cm_ = LinearSegmentedColormap.from_list('bo', ['#f47230', '#efefef', '#257de0'])
fig, ax = plt.subplots(figsize=(10.5, 9)); im = ax.imshow(cor, cmap=cm_, vmin=-1, vmax=1)
ax.set_xticks(range(17), FEATS, rotation=60, ha='right', fontsize=9); ax.set_yticks(range(17), FEATS, fontsize=9)
for i in range(17):
    for j in range(17):
        v = cor.iat[i, j]
        if i != j and abs(v) >= .5: ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=8, color='white' if abs(v) > .75 else C_TEXT)
fig.colorbar(im, ax=ax, shrink=.7, label='상관계수')
pairs = cor.where(np.triu(np.ones((17, 17), bool), 1)).stack()
pairs = pairs.loc[pairs.abs().sort_values(ascending=False).index]
ax.set_title('몇몇 공정값은 짝을 지어 함께 움직인다', loc='left', fontsize=14)
fig.text(.01, .005, f'읽는 법: 파랑은 함께 오름, 주황은 반대로 움직임. 0.5 이상만 숫자 표시. 학습 구간 {len(eda):,}개 shot. 원인은 알 수 없음. 팀 계산, KAMP 원자료', fontsize=8.5, color=C_SUB)
fig.tight_layout(rect=(0, .02, 1, 1)); fig.savefig(FIG / 'fig_eda2_corr.png', dpi=150); display(fig); plt.close(fig)
OUT['eda_corr'] = [{'변수 1': a, '변수 2': b, '상관': round(float(v), 2)} for (a, b), v in pairs.head(6).items()]
OUT['eda_corr_n07'] = int((pairs.abs() >= .7).sum()); pd.DataFrame(OUT['eda_corr'])
""")
code(r"""
# c2-05 생산 순서에 따른 불량률과 대기온도 (두 그림으로 나눠 그림)
blk = np.arange(len(eda)) // 1000; t_ = eda.groupby(blk).agg(rate=(TARGET, 'mean'), temp=('대기온도', 'mean'))
fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
a1.bar(t_.index + .5, t_['rate'] * 100, width=.85, color=C_RULE); a1.set_ylabel('불량 판정률 (%)')
a2.plot(t_.index + .5, t_['temp'], color=C_MODEL, lw=2); a2.set_ylabel('대기온도 (℃)'); a2.set_xlabel('행 위치 (천 행)')
for a in (a1, a2): a.grid(axis='y', color='#eeeeee')
a1.set_title(f"불량은 고르게 나지 않고 특정 구간에 몰린다 (1,000행 단위 {t_['rate'].min():.1%}~{t_['rate'].max():.1%})", loc='left', fontsize=13)
fig.text(.01, .005, '읽는 법: 막대가 높은 곳에 불량 판정이 몰려 있다. 학습 구간만 표시, 행 순서를 생산 순서로 가정. 팀 계산, KAMP 원자료', fontsize=8.5, color=C_SUB)
fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(FIG / 'fig_eda3_order.png', dpi=150); display(fig); plt.close(fig)
OUT['eda_order'] = {'min': round(float(t_['rate'].min()), 4), 'max': round(float(t_['rate'].max()), 4), 'temp_rate_corr': round(float(t_['rate'].corr(t_['temp'])), 2)}
print(OUT['eda_order'])
""")
code(r"""
# c2-06 튀는 값(IQR 기준)과 학습, 평가 구간의 차이 (표시만 하고 지우지 않음)
q1, q3 = eda[FEATS].quantile(.25), eda[FEATS].quantile(.75); lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
out_ = (eda[FEATS] < lo) | (eda[FEATS] > hi); bad_ = eda[TARGET] == 1
tmin, tmax = eda[FEATS].min(), eda[FEATS].max(); Xt = X.iloc[te]
rng_ = pd.DataFrame({'튀는 값 개수': out_.sum(), '튀는 값의 불량률': [eda.loc[out_[c], TARGET].mean() for c in FEATS],
    '평가 구간이 학습 범위를 벗어난 비율': ((Xt < tmin) | (Xt > tmax)).mean()}).sort_values('튀는 값 개수', ascending=False)
rng_.round(3).to_csv(PROC / 'eda_outlier_shift.csv', encoding='utf-8-sig')
any_ = out_.any(axis=1)
OUT['eda_outlier'] = {'any_n': int(any_.sum()), 'any_rate': round(float(eda.loc[any_, TARGET].mean()), 4), 'none_n': int((~any_).sum()), 'any_def': int(eda.loc[any_, TARGET].sum()), 'none_def': int(eda.loc[~any_, TARGET].sum()),
    'shift_top': [{'변수': k, '비율': round(float(v), 4)} for k, v in rng_['평가 구간이 학습 범위를 벗어난 비율'].sort_values(ascending=False).head(3).items()]}
hi_v = eda['저속속도(m/s)'] > 0.35
grp = (hi_v != hi_v.shift()).cumsum()[hi_v]
lo_v = eda['저속속도(m/s)'] < 0.30
OUT['eda_low_speed'] = {'n': int(hi_v.sum()), 'def': int(eda.loc[hi_v, TARGET].sum()), 'runs': int(grp.nunique()), 'run_max': int(grp.value_counts().max()), 'first': int(eda.index[hi_v].min()), 'last': int(eda.index[hi_v].max()), 'low_n': int(lo_v.sum()), 'low_def': int(eda.loc[lo_v, TARGET].sum())}
print(OUT['eda_outlier']); print('저속속도 0.35 초과:', OUT['eda_low_speed'])
rng_.round(3)
""")

md('''
## 3. 분석: 판정 규칙대로 (모델 선택은 학습 구간 안에서만)
- 재현율@k: 점수 상위 k%를 검사했을 때 잡은 불량 / 전체 불량.
- 점수가 같은 행(동점)이 경계에 걸리면, 동점 묶음에서 남은 자리 비율만큼 불량을 센다(**동점 기대값**). 행 순서로 동점을 끊으면 불량 덩어리 위치에 따라 결과가 흔들리기 때문이다.
''')
code(r'''
# c3-01 평가 함수와 기준선
def caught(score, yy, rate):
    """상위 rate 검사 시 잡은 불량 수(동점 기대값)."""
    k = max(1, int(round(len(yy) * rate)))
    s = np.asarray(score, float); order = np.argsort(-s, kind='stable')
    thr = s[order[k - 1]]
    above = s > thr; tie = s == thr
    slots = k - above.sum()
    return float(yy[above].sum() + yy[tie].sum() * slots / tie.sum())
def recall_at(score, yy, rate): return caught(score, yy, rate) / yy.sum()

def range_rule(Xtr, ytr, Xev):
    ok = Xtr[ytr == 0]; lo, hi = ok.quantile(.01), ok.quantile(.99)
    return ((Xev < lo) | (Xev > hi)).sum(axis=1).values.astype(float)

CANDS = {
    '로지스틱(C=1)':  lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000, class_weight='balanced')),
    '로지스틱(C=0.1)': lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000, class_weight='balanced')),
    '랜덤포레스트(leaf20)': lambda: RandomForestClassifier(300, min_samples_leaf=20, n_jobs=-1, random_state=SEED, class_weight='balanced_subsample'),
    '랜덤포레스트(leaf50)': lambda: RandomForestClassifier(300, min_samples_leaf=50, n_jobs=-1, random_state=SEED, class_weight='balanced_subsample'),
}
def fit_score(name, itr, iev):
    m = CANDS[name]().fit(X.iloc[itr], y[itr]); return m.predict_proba(X.iloc[iev])[:, 1]
''')

code(r'''
# c3-02 모델 선택: 학습 구간의 앞 80%로 배우고 마지막 20%로 검증 (평가 구간은 쓰지 않음)
cut = int(len(tr) * 0.8); itr, ival = tr[:cut], tr[cut:]
sel = []
for name in CANDS:
    sel.append({'후보': name, '검증 재현율@10%': round(recall_at(fit_score(name, itr, ival), y[ival], .10), 3)})
sel.append({'후보': '정상범위 규칙(참고)', '검증 재현율@10%': round(recall_at(range_rule(X.iloc[itr], y[itr], X.iloc[ival]), y[ival], .10), 3)})
sel = pd.DataFrame(sel); print(sel.to_string(index=False))
BEST = sel[sel['후보'] != '정상범위 규칙(참고)'].sort_values('검증 재현율@10%', ascending=False).iloc[0]['후보']
print('선택 모델:', BEST, '| 검증 구간 불량', int(y[ival].sum()))
sel.to_csv(PROC / 'model_selection.csv', index=False, encoding='utf-8-sig')
OUT.update(best_model=BEST, val_def=int(y[ival].sum()), selection=sel.to_dict('records'))
''')

code(r'''
# c3-03 평가 구간 채점 (최종 1회) + 판정
s_model = fit_score(BEST, tr, te)
s_rule = range_rule(X.iloc[tr], y[tr], X.iloc[te])
yt = y[te]; k10 = int(round(len(te) * .10))
res = {
  'model_recall': recall_at(s_model, yt, .10), 'rule_recall': recall_at(s_rule, yt, .10), 'random_recall': k10 / len(te),
  'model_caught': caught(s_model, yt, .10), 'rule_caught': caught(s_rule, yt, .10), 'random_caught': yt.sum() * k10 / len(te),
  'k10': k10, 'model_ap': average_precision_score(yt, s_model), 'rule_ap': average_precision_score(yt, s_rule)}
res['model_prec'] = res['model_caught'] / k10; res['rule_prec'] = res['rule_caught'] / k10
diff = res['model_recall'] - res['rule_recall']
verdict = '채택' if diff >= 0.10 else ('조건부' if diff > 0 else '반대 결과')
res.update(diff=diff, verdict=verdict)
for k_, v in res.items(): print(f'{k_:14s} {v:.3f}' if isinstance(v, float) else f'{k_:14s} {v}')
OUT['main'] = {k_: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k_, v in res.items()}
''')

code(r'''
# c3-04 민감도 9개 조합(분할 60/70/80 × 검사 5/10/20%): 흔들림 폭 보고용(판정에는 쓰지 않음)
rows = []
for f in (.6, .7, .8):
    a, b = split_at(f)
    sm, sr = fit_score(BEST, a, b), range_rule(X.iloc[a], y[a], X.iloc[b])
    for r in (.05, .10, .20):
        rm, rr = recall_at(sm, y[b], r), recall_at(sr, y[b], r)
        rows.append({'분할': f'{int(f*100)}:{100-int(f*100)}', '검사비율': f'{int(r*100)}%', '평가 불량': int(y[b].sum()),
                     '평가 불량률': round(y[b].mean(), 3), '모델 재현율': round(rm, 3), '규칙 재현율': round(rr, 3),
                     '모델 잡은 불량': round(caught(sm, y[b], r)), '규칙 잡은 불량': round(caught(sr, y[b], r)),
                     '개선 폭': round(rm - rr, 3)})
sens = pd.DataFrame(rows); sens.to_csv(PROC / 'sensitivity.csv', index=False, encoding='utf-8-sig')
print(sens.to_string(index=False))
OUT.update(sens_min=float(sens['개선 폭'].min()), sens_max=float(sens['개선 폭'].max()),
           sens_reversed=int((sens['개선 폭'] <= 0).sum()), sensitivity=sens.to_dict('records'))
''')

code(r'''
# c3-05 가장 효과적인 검사 비율(사전 정의): 1%p 더 검사할 때 새로 잡히는 불량 비율이 평가 구간 불량률 이하로 처음 떨어지는 지점
rates = np.arange(1, 51) / 100
cm = np.array([caught(s_model, yt, r) for r in rates]); cr = np.array([caught(s_rule, yt, r) for r in rates])
size = np.diff(np.r_[0, np.round(len(yt) * rates)])
marg = np.diff(np.r_[0, cm]) / size
base = yt.mean()
hit = np.where(marg <= base)[0]
eff = int(round(rates[hit[0]] * 100)) if len(hit) else None
curve = pd.DataFrame({'검사비율(%)': np.round(rates * 100).astype(int), '모델 재현율': (cm / yt.sum()).round(3),
                      '규칙 재현율': (cr / yt.sum()).round(3), '무작위 재현율': rates.round(3), '모델 추가 1%p 적중률': marg.round(3)})
curve.to_csv(PROC / 'curve.csv', index=False, encoding='utf-8-sig')
print('가장 효과적인 검사 비율:', eff, '% | 평가 구간 불량률', round(base, 3))
print(curve.iloc[[0, 4, 9, 14, 19, 29, 39, 49]].to_string(index=False))
OUT.update(effective_rate=eff, curve_at={int(round(r*100)): round(float(c / yt.sum()), 3) for r, c in zip(rates, cm) if int(round(r*100)) in (5, 10, 20, 30, 50)})
''')

code(r'''
# c3-06 누수 비교(부록): 같은 모델을 무작위로 나누면? + 가이드북 방식(전체 87,288행, 무작위 7:3) 정확도
ia, ib = train_test_split(np.arange(n), test_size=.3, random_state=SEED, stratify=y)
leak_recall = recall_at(fit_score(BEST, ia, ib), y[ib], .10)
Xa, ya = df[FEATS], df[TARGET].values
ja, jb = train_test_split(np.arange(len(df)), test_size=.3, random_state=SEED, stratify=ya)
rf_all = RandomForestClassifier(300, n_jobs=-1, random_state=SEED).fit(Xa.iloc[ja], ya[ja])
acc_all = accuracy_score(ya[jb], rf_all.predict(Xa.iloc[jb]))
print(f'무작위 분할 재현율@10% {leak_recall:.3f} vs 시간순 {res["model_recall"]:.3f} | 전체, 무작위 RF 정확도 {acc_all:.4f}')
OUT.update(leak_recall=round(leak_recall, 4), guidebook_style_acc=round(acc_all, 4))
''')

code(r'''
# c3-07 보조 질문(연관만): 학습 구간에서 변수별 5분위 불량률: 가장 높은 분위 / 가장 낮은 분위
dtr = d.iloc[tr]; rows = []
for c in FEATS:
    try: g = pd.qcut(dtr[c], 5, duplicates='drop')
    except ValueError: continue
    r_ = dtr.groupby(g, observed=True)[TARGET].agg(['mean', 'size'])
    if len(r_) < 2: continue
    rows.append({'변수': c, '최고 분위 불량률': round(r_['mean'].max(), 3), '최저 분위 불량률': round(r_['mean'].min(), 3),
                 '최고 분위 구간': str(r_['mean'].idxmax()), '최고 분위 shot 수': int(r_.loc[r_['mean'].idxmax(), 'size']), '차이(%p)': round((r_['mean'].max() - r_['mean'].min()) * 100, 1)})
assoc = pd.DataFrame(rows).sort_values('차이(%p)', ascending=False)
assoc.to_csv(PROC / 'association.csv', index=False, encoding='utf-8-sig')
print(assoc.head(8).to_string(index=False))
OUT['assoc_top'] = assoc.head(5).to_dict('records')
''')

md('## 4. 차트 (차트마다 "무엇을 보면 되는가"를 제목 아래 한 줄로)')
code(r'''
# c4-01 핵심 차트: 검사 비율별 잡은 불량 비율 (슬라이드 4)
fig, ax = plt.subplots(figsize=(8, 4.8))
ax.plot(curve['검사비율(%)'], curve['모델 재현율'], color=C_MODEL, lw=2, label='AI 모델(랜덤포레스트)')
ax.plot(curve['검사비율(%)'], curve['규칙 재현율'], color=C_RULE, lw=2, label='정상범위 규칙')
ax.plot(curve['검사비율(%)'], curve['무작위 재현율'], color=C_RAND, lw=2, ls='--', label='무작위 검사')
ax.axvline(10, color='#cccccc', lw=1, zorder=0)
for v, c in ((res['model_recall'], C_MODEL), (res['rule_recall'], C_RULE)):
    ax.plot(10, v, 'o', ms=8, color=c, mec='white', mew=2)
ax.annotate(f"AI 모델 {res['model_recall']:.0%}\n({res['model_caught']:.0f}/{yt.sum()}건)", (10, res['model_recall']), (13, res['model_recall'] - .02), color=C_TEXT, fontsize=10)
ax.annotate(f"규칙 {res['rule_recall']:.0%} ({res['rule_caught']:.0f}건)", (10, res['rule_recall']), (13, res['rule_recall'] - .06), color=C_TEXT, fontsize=10)
ax.set_xlabel('검사 비율 (%): 의심 점수 높은 순'); ax.set_ylabel('잡은 불량 비율 (재현율)')
ax.set_ylim(0, 1); ax.set_xlim(0, 50); ax.grid(axis='y', color='#eeeeee'); ax.legend(frameon=False, loc='upper left')
ax.set_title('같은 10%를 검사해도 AI 모델 순서로 고르면 불량을 3배 넘게 잡는다', loc='left', fontsize=13, color=C_TEXT)
fig.text(0.01, 0.005, f"읽는 법: 선이 높을수록 같은 양을 검사해서 불량을 더 많이 찾은 것. 평가 구간 {len(te):,}개 shot(불량 {yt.sum():,}건). 팀 계산, KAMP 원자료", fontsize=8.5, color=C_SUB)
fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(FIG / 'fig1_curve.png', dpi=200); display(fig); plt.close(fig)
''')

code(r'''
# c4-02 민감도 차트: 9개 조합의 개선 폭 (슬라이드 5)
fig, ax = plt.subplots(figsize=(8, 4.2))
order = ['5%', '10%', '20%']; xs = {o: i for i, o in enumerate(order)}
for (sp, g), mk in zip(sens.groupby('분할', sort=False), ['o', 's', 'D']):
    ax.plot([xs[o] for o in g['검사비율']], g['개선 폭'], marker=mk, ms=8, lw=1.5, color={'60:40': '#00b894', '70:30': C_MODEL, '80:20': '#6a4ce2'}[sp], label=f'학습:평가 = {sp}', mec='white', mew=1.5)
ax.axhline(0.10, color=C_RULE, lw=1.5, ls='--'); ax.text(2.05, 0.10, '판정선 0.10', color=C_TEXT, va='center', fontsize=9)
ax.axhline(0, color='#999999', lw=1)
ax.set_xticks(range(3), order); ax.set_xlabel('검사 비율'); ax.set_ylabel('AI 모델이 규칙보다 더 잡은 비율')
ax.grid(axis='y', color='#eeeeee'); ax.legend(frameon=False, ncol=3, loc='upper left')
ax.set_title(f"검사 비율, 나누는 지점을 바꿔도 AI 모델이 늘 더 잡았다 (+{sens['개선 폭'].min():.2f}~+{sens['개선 폭'].max():.2f})", loc='left', fontsize=13, color=C_TEXT)
fig.text(0.01, 0.005, '읽는 법: 점이 0선보다 위면 AI 모델이 규칙보다 불량을 더 잡은 것. 주황 점선(0.10)은 분석 전에 정한 합격선. 팀 계산, KAMP 원자료', fontsize=8.5, color=C_SUB)
fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(FIG / 'fig2_sensitivity.png', dpi=200); display(fig); plt.close(fig)
''')

code(r'''
# c4-03 정제 깔때기 (슬라이드 3)
labels = ['원본 전체', '합성 추정 제외\n(분석 표본)', '학습 구간\n(앞 70%)', '평가 구간\n(뒤 30%)']
vals = track.loc['행 수'].values; defs = track.loc['불량'].values
fig, ax = plt.subplots(figsize=(8, 3.6))
bars = ax.barh(range(4)[::-1], vals, color=['#cccccc', C_MODEL, '#84b9f3', '#84b9f3'], height=.6)
for i, (v, dd) in enumerate(zip(vals, defs)):
    ax.text(v + 800, 3 - i, f'{v:,}행 (불량 {dd:,}건, {dd/v:.1%})', va='center', fontsize=10, color=C_TEXT)
ax.set_yticks(range(4)[::-1], labels); ax.set_xlim(0, vals[0] * 1.45); ax.set_xticks([])
ax.spines['bottom'].set_visible(False)
ax.set_title('87,288행 중 원본으로 보이는 48,421행만 분석했다', loc='left', fontsize=13, color=C_TEXT)
fig.text(0.01, 0.005, '읽는 법: 뒤쪽 38,867행은 전부 불량, 긴 소수값이라 합성(증강)으로 추정해 제외(원자료는 수정 안 함). 팀 계산, KAMP 원자료', fontsize=8.5, color=C_SUB)
fig.tight_layout(rect=(0, .04, 1, 1)); fig.savefig(FIG / 'fig3_funnel.png', dpi=200); display(fig); plt.close(fig)
''')

code(r'''
# c4-04 부록 차트: 합성 추정 근거(행 위치별 긴 소수값 비율과 불량 비율)
blk = np.arange(len(df)) // 2000
g = pd.DataFrame({'긴 소수값 비율': df['syn'].groupby(blk).mean(), '불량 비율': df[TARGET].groupby(blk).mean()})
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.plot(g.index * 2000, g['불량 비율'], color=C_RULE, lw=2, label='불량 비율')
ax.plot(g.index * 2000, g['긴 소수값 비율'], color=C_MODEL, lw=2, label='긴 소수값 행 비율')
ax.axvline(last_run_start, color='#999999', ls='--', lw=1); ax.text(last_run_start + 500, .5, f'{last_run_start:,}행부터', fontsize=9, color=C_TEXT)
ax.set_xlabel('행 위치'); ax.set_ylabel('비율'); ax.set_ylim(0, 1.05); ax.legend(frameon=False, loc='center left'); ax.grid(axis='y', color='#eeeeee')
ax.set_title('48,421행 이후는 전부 불량이고 소수 자릿수도 달라진다', loc='left', fontsize=13, color=C_TEXT)
fig.text(0.01, 0.005, '읽는 법: 두 선이 같은 지점에서 함께 1로 뛴다 → 원본과 다른 방식으로 만들어진 행으로 추정(제공처 미확인). 팀 계산', fontsize=8.5, color=C_SUB)
fig.tight_layout(rect=(0, .04, 1, 1)); fig.savefig(FIG / 'figA_synthetic.png', dpi=200); display(fig); plt.close(fig)
''')

code(r'''
# c4-05 부록 차트: 누수 비교
fig, ax = plt.subplots(figsize=(7, 3))
vals2 = [res['model_recall'], leak_recall]; labs = ['시간순 분할\n(현장과 같은 조건)', '무작위 분할\n(이웃 행이 학습에 섞임)']
ax.barh([1, 0], vals2, color=[C_MODEL, '#cccccc'], height=.55)
for i, v in enumerate(vals2): ax.text(v + .01, 1 - i, f'{v:.0%}', va='center', fontsize=11, color=C_TEXT)
ax.set_yticks([1, 0], labs); ax.set_xlim(0, 1.15); ax.set_xticks([]); ax.spines['bottom'].set_visible(False)
ax.set_title('무작위로 나누면 성능이 부풀어 보인다', loc='left', fontsize=13, color=C_TEXT)
fig.text(0.01, 0.01, '읽는 법: 같은 모델, 같은 데이터, 나누는 방식만 다름. 상위 10% 검사 시 재현율. 팀 계산, KAMP 원자료', fontsize=8.5, color=C_SUB)
fig.tight_layout(rect=(0, .05, 1, 1)); fig.savefig(FIG / 'figA_leakage.png', dpi=200); display(fig); plt.close(fig)
''')

md("""## 5. 추가 분석: 최근 흐름 변수 (판정 규칙 고정 후 등록, 본 판정 불변)
- 2026-12-02 13:32 결과 계산 전에 설계를 판정 규칙 문서와 커밋(809a27b)으로 등록했다.
- 공정 변수마다 직전 N개 shot의 평균(현재 shot 제외)과 '현재값 - 평균'을 더한다. 불량여부는 쓰지 않는다.
- 후보 4개를 학습 구간 마지막 20% 검증으로만 고르고, 평가 구간은 한 번만 채점한다.""")
code(r"""
# c5-01 최근 흐름 변수 만들기 (과거 행만 사용)
from sklearn.ensemble import HistGradientBoostingClassifier
def roll_feats(N):
    past = X.shift(1).rolling(N, min_periods=1).mean()
    past = past.fillna(X.iloc[0])            # 첫 행은 직전 값이 없어 자기 값으로 채움
    out = X.copy()
    for c in FEATS:
        out[f'{c}_직전{N}평균'] = past[c]; out[f'{c}_변화{N}'] = X[c] - past[c]
    return out
XR = {N: roll_feats(N) for N in (10, 50)}
print({N: v.shape for N, v in XR.items()})
""")
code(r"""
# c5-02 후보 선택: 학습 구간 마지막 20% 검증 (평가 구간은 쓰지 않음)
CANDS2 = {
  ('랜덤포레스트', 10): lambda: RandomForestClassifier(300, min_samples_leaf=20, n_jobs=-1, random_state=SEED, class_weight='balanced_subsample'),
  ('랜덤포레스트', 50): lambda: RandomForestClassifier(300, min_samples_leaf=20, n_jobs=-1, random_state=SEED, class_weight='balanced_subsample'),
  ('그래디언트 부스팅', 10): lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight='balanced', random_state=SEED),
  ('그래디언트 부스팅', 50): lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight='balanced', random_state=SEED)}
def fit_score2(key, itr_, iev_):
    XX = XR[key[1]]; m = CANDS2[key]().fit(XX.iloc[itr_], y[itr_]); return m.predict_proba(XX.iloc[iev_])[:, 1]
sel2 = pd.DataFrame([{'후보': f'{k[0]}(직전 {k[1]}개)', 'key': k, '검증 재현율@10%': round(recall_at(fit_score2(k, itr, ival), y[ival], .10), 3)} for k in CANDS2])
print(sel2.drop(columns='key').to_string(index=False)); print('참고: 본 분석 선택 모델 검증값', sel.loc[sel['후보'] == BEST, '검증 재현율@10%'].item())
BEST2 = sel2.sort_values('검증 재현율@10%', ascending=False).iloc[0]['key']
print('선택:', BEST2)
sel2.drop(columns='key').to_csv(PROC / 'extra_selection.csv', index=False, encoding='utf-8-sig')
""")
code(r"""
# c5-03 평가 구간 1회 채점 + 민감도 9개 조합(참고)
s_x = fit_score2(BEST2, tr, te)
ex = {'model': f'{BEST2[0]}(직전 {BEST2[1]}개)', 'recall': recall_at(s_x, yt, .10), 'caught': caught(s_x, yt, .10),
      'ap': average_precision_score(yt, s_x), 'base_recall': res['model_recall'], 'base_caught': res['model_caught'], 'rule_recall': res['rule_recall']}
ex['prec'] = ex['caught'] / k10
rows2 = []
for f in (.6, .7, .8):
    a, b = split_at(f); sx = fit_score2(BEST2, a, b); sr = range_rule(X.iloc[a], y[a], X.iloc[b])
    for r in (.05, .10, .20):
        rows2.append({'분할': f'{int(f*100)}:{100-int(f*100)}', '검사비율': f'{int(r*100)}%', '추가모델 재현율': round(recall_at(sx, y[b], r), 3), '규칙 재현율': round(recall_at(sr, y[b], r), 3)})
sens2 = pd.DataFrame(rows2); sens2['차이'] = (sens2['추가모델 재현율'] - sens2['규칙 재현율']).round(3)
sens2 = sens2.merge(sens[['분할', '검사비율', '모델 재현율']].rename(columns={'모델 재현율': '본 모델 재현율'}), on=['분할', '검사비율'])
sens2.to_csv(PROC / 'extra_sensitivity.csv', index=False, encoding='utf-8-sig')
cx = np.array([caught(s_x, yt, r) for r in rates]); curve['추가모델 재현율'] = (cx / yt.sum()).round(3); curve.to_csv(PROC / 'curve.csv', index=False, encoding='utf-8-sig')
for k_, v in ex.items(): print(k_, round(v, 3) if isinstance(v, float) else v)
print(sens2.to_string(index=False))
OUT['extra'] = {k_: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k_, v in ex.items()}
OUT['extra']['sensitivity'] = sens2.to_dict('records'); OUT['extra']['selection'] = sel2.drop(columns='key').to_dict('records')
""")
code(r"""
# c5-04 부록 차트: 본 모델 vs 추가 모델 vs 규칙
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.plot(curve['검사비율(%)'], curve['추가모델 재현율'], color='#6a4ce2', lw=2, label='추가 모델(최근 흐름 변수)')
ax.plot(curve['검사비율(%)'], curve['모델 재현율'], color=C_MODEL, lw=2, label='본 분석 AI 모델')
ax.plot(curve['검사비율(%)'], curve['규칙 재현율'], color=C_RULE, lw=2, label='정상범위 규칙')
ax.plot(curve['검사비율(%)'], curve['무작위 재현율'], color=C_RAND, lw=2, ls='--', label='무작위 검사')
ax.axvline(10, color='#cccccc', lw=1, zorder=0)
ax.set_xlabel('검사 비율 (%): 의심 점수 높은 순'); ax.set_ylabel('찾은 불량 판정 비율'); ax.set_ylim(0, 1); ax.set_xlim(0, 50)
ax.grid(axis='y', color='#eeeeee'); ax.legend(frameon=False, loc='lower right')
ax.set_title(f"최근 흐름을 더하면 10% 검사로 {ex['recall']:.0%}까지 찾는다 (본 분석 {res['model_recall']:.0%})", loc='left', fontsize=12.5, color=C_TEXT)
fig.text(0.01, 0.005, '읽는 법: 보라 선이 파란 선보다 위면 흐름 정보가 도움이 된 것. 규칙 고정 후 추가 분석(참고). 팀 계산, KAMP 원자료', fontsize=8.5, color=C_SUB)
fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(FIG / 'figA_extra.png', dpi=200); display(fig); plt.close(fig)
""")

md("""## 6. 추가 분석: CatBoost (2026-12-02 13:52 결과 계산 전 등록, 커밋 58478be, 본 판정 불변)""")
code(r"""
# c5-05 CatBoost 후보 2개: 학습 구간 검증으로 선택 → 평가 구간 1회 채점 → 민감도(참고)
from catboost import CatBoostClassifier
XC = {'기본 변수 17개': X, '흐름 변수 포함 51개': XR[10]}
def fit_cb(name, itr_, iev_):
    m = CatBoostClassifier(iterations=500, learning_rate=0.05, depth=6, auto_class_weights='Balanced', random_seed=SEED, verbose=0, allow_writing_files=False, thread_count=-1)
    XX = XC[name]; m.fit(XX.iloc[itr_], y[itr_]); return m.predict_proba(XX.iloc[iev_])[:, 1]
sel3 = pd.DataFrame([{'후보': f'CatBoost({k})', 'key': k, '검증 재현율@10%': round(recall_at(fit_cb(k, itr, ival), y[ival], .10), 3)} for k in XC])
print(sel3.drop(columns='key').to_string(index=False))
BEST3 = sel3.sort_values('검증 재현율@10%', ascending=False).iloc[0]['key']; print('선택:', BEST3)
s_c = fit_cb(BEST3, tr, te)
cb = {'model': f'CatBoost({BEST3})', 'recall': recall_at(s_c, yt, .10), 'caught': caught(s_c, yt, .10), 'ap': average_precision_score(yt, s_c)}
cb['prec'] = cb['caught'] / k10
rows3 = []
for f in (.6, .7, .8):
    a, b = split_at(f); sc_ = fit_cb(BEST3, a, b); sr = range_rule(X.iloc[a], y[a], X.iloc[b])
    for r in (.05, .10, .20):
        rows3.append({'분할': f'{int(f*100)}:{100-int(f*100)}', '검사비율': f'{int(r*100)}%', 'CatBoost 재현율': round(recall_at(sc_, y[b], r), 3), '규칙 재현율': round(recall_at(sr, y[b], r), 3)})
sens3 = pd.DataFrame(rows3); sens3['차이'] = (sens3['CatBoost 재현율'] - sens3['규칙 재현율']).round(3)
sens3 = sens3.merge(sens[['분할', '검사비율', '모델 재현율']].rename(columns={'모델 재현율': '본 모델 재현율'}), on=['분할', '검사비율'])
sens3.to_csv(PROC / 'catboost_sensitivity.csv', index=False, encoding='utf-8-sig')
for k_, v in cb.items(): print(k_, round(v, 3) if isinstance(v, float) else v)
print(sens3.to_string(index=False))
OUT['catboost'] = {k_: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k_, v in cb.items()}
OUT['catboost']['sensitivity'] = sens3.to_dict('records'); OUT['catboost']['selection'] = sel3.drop(columns='key').to_dict('records')
""")

code(r'''
# c6-01 슬라이드, 보고서 수치 내보내기 (손으로 옮겨 적지 않는다)
def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, list): return [clean(v) for v in o]
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return round(float(o), 4)
    return o
(PROC / 'slides_data.json').write_text(json.dumps(clean(OUT), ensure_ascii=False, indent=1), encoding='utf-8')
print('판정:', OUT['main']['verdict'], '| 개선 폭', OUT['main']['diff'], '| 민감도', OUT['sens_min'], '~', OUT['sens_max'])
''')

nb = nbf.v4.new_notebook(); nb['cells'] = cells
nb['metadata']['kernelspec'] = {'name': 'py311', 'display_name': 'Python 3.11', 'language': 'python'}
nbf.write(nb, OUT); print('written', OUT)
