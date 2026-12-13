"""ESOL Solubility — a step-by-step ML workflow WIZARD (teaching + product).

Run:  streamlit run experiments/001_esol_mlp/app.py

Not auto-run-everything. You click through one step at a time:
开始 → 加载数据 → EDA → 特征工程 → 建模 → 评估 → 变量/模型选择 → 总结.
Each step explains what it'll do (心理预期), lets you tune, runs on demand, and
shows THAT step's output before you go on. Real data, real PyTorch.

Matplotlib labels are English on purpose (no CJK font → 方块); Chinese is in markdown.
"""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from rdkit import Chem
from rdkit.Chem import Descriptors, Draw

import pipeline as P
from src.datasets import esol as E

st.set_page_config(page_title="ESOL 溶解度 — ML 向导", layout="wide")


# --------------------------------- datasets ------------------------------------
_HERE = pathlib.Path(__file__).resolve().parent
DATASETS = {
    "esol": {
        "label": "ESOL / Delaney", "n": 1128, "path": str(E.DEFAULT_CSV),
        "smiles": "smiles", "target": "measured log solubility in mols per litre",
        "brief": "ESOL(Delaney, 2004),经 MoleculeNet / DeepChem 整理的 **1,128** 个有机小分子水溶解度。"
                 "化学 ML 最常用的**小型标准基准** —— 干净、好上手。",
    },
    "aqsoldb": {
        "label": "AqSolDB", "n": 9982, "path": str(pathlib.Path(E.DEFAULT_CSV).parent / "aqsoldb.csv"),
        "smiles": "SMILES", "target": "Solubility",
        "brief": "AqSolDB(Sorkun 等, 2019, *Scientific Data*),从 9 个来源汇总去重的 **9,982** 个化合物水溶解度,"
                 "目前最大的公开『精选』水溶解度集,约为 ESOL 的 **9 倍**。",
    },
}


def ds_cfg():
    return DATASETS[ss.get("dataset", "esol")]


# ----------------------------- cached data helpers -----------------------------
@st.cache_data
def get_raw_df(dataset: str):
    return pd.read_csv(DATASETS[dataset]["path"])


@st.cache_data
def load_raw_ds(dataset: str):
    d = DATASETS[dataset]
    df = pd.read_csv(d["path"])
    sub = df[[d["smiles"], d["target"]]].dropna()
    return sub[d["smiles"]].astype(str).tolist(), sub[d["target"]].to_numpy(float)


@st.cache_data(show_spinner="准备特征…")
def get_features(which: str, dataset: str):
    d = DATASETS[dataset]
    if which == "csv6":  # numeric columns already in the file (drop target + any 'predicted' leak)
        df = get_raw_df(dataset)
        num = df.select_dtypes(include="number").columns.tolist()
        cols = [c for c in num if c != d["target"] and "predicted" not in c.lower()]
        sub = df[cols + [d["target"], d["smiles"]]].dropna()
        return (sub[cols].to_numpy(float), sub[d["target"]].to_numpy(float),
                sub[d["smiles"]].astype(str).tolist(), cols)
    smiles, y = load_raw_ds(dataset)
    X, ok, names = P.featurize(smiles, which)
    return X, y[ok], [s for s, o in zip(smiles, ok) if o], names


@st.cache_data(show_spinner="计算特征重要性 (RandomForest)…")
def training_importance(X, y):
    return P.feature_importance(X, y)


def partition(n):
    return P.split_indices(n, seed=0, val_frac=ss.get("val_frac", 0.1),
                           test_frac=ss.get("test_frac", 0.1))


def current_split(smiles):
    return P.split_key(ss["dataset"], smiles, ss.get("val_frac", 0.1), ss.get("test_frac", 0.1))


def working_set():
    """Features + target for the chosen dataset, optionally down-sampled."""
    X, y, smiles, names = get_features(ss.get("which", "csv6"), ss.get("dataset", "esol"))
    n = min(int(ss.get("n_sample", len(y))), len(y))
    return X[:n], y[:n], smiles[:n], names


# ------------------------------- state + header --------------------------------
ss = st.session_state
# Keep the selected columns when Streamlit removes the step 3 widget.
if "xcols" in ss:
    ss["xcols"] = ss["xcols"]
ss.setdefault("step", 0)
ss.setdefault("runs", [])
ss.setdefault("result", None)
ss.setdefault("dataset", "esol")

STEPS = ["🎯 开始", "① 加载数据", "② EDA 探索", "③ 特征工程", "④ 建模训练",
         "⑤ 评估", "⑥ 变量 & 模型选择", "⑦ 总结"]

st.title("🧪 分子溶解度预测 — 一步步 ML 向导")
st.caption("目标:给一个分子,预测它的水溶解度 logS。真数据、真在跑、你点着走,每步都能看结果 + 调参。")
crumb = "  ".join(f"**:red[{t}]**" if i == ss.step else f":gray[{t}]" for i, t in enumerate(STEPS))
st.markdown(crumb)
st.progress(ss.step / (len(STEPS) - 1))
st.divider()

if st.sidebar.button("🔄 从头开始", use_container_width=True):
    ss.step = 0
    st.rerun()
st.sidebar.caption("用「下一步 / 上一步」推进。每步的可调项就在那一步页面里。")


def nav(next_label="下一步 →", next_disabled=False, next_help=None):
    c1, _, c3 = st.columns([1, 5, 1.4])
    if ss.step > 0 and c1.button("← 上一步", use_container_width=True):
        ss.step -= 1
        st.rerun()
    if ss.step < len(STEPS) - 1:
        if c3.button(next_label, type="primary", use_container_width=True,
                     disabled=next_disabled, help=next_help):
            ss.step += 1
            st.rerun()


step = ss.step

# ============================== 0. welcome ====================================
if step == 0:
    st.subheader("先给你一个心理预期 —— 接下来会发生什么")
    st.markdown(
        "我们会**一步一步**走完一个完整的机器学习项目。**不会一上来全自动跑完** —— "
        "每一步你都先看到“这步要干嘛”,可以调,点运行,看到**这一步的结果**,满意了再点「下一步」。\n\n"
        "整条路:\n"
        "1. **加载数据** — 先看清数据长什么样\n"
        "2. **EDA 探索** — 看分布、看哪些特征和目标有关\n"
        "3. **特征工程** — 把分子变成数字、切分、标准化(可调)\n"
        "4. **建模训练** — 教一个小模型,实时看误差下降(可调)\n"
        "5. **评估** — 它对没见过的分子准不准\n"
        "6. **变量 & 模型选择** — 挑特征、对比多个版本、选最好\n"
        "7. **总结**\n\n"
        "**要预测的目标**:`logS` = 水溶解度的对数,**越负越难溶**。准备好了就开始 👇")
    _, _, c3 = st.columns([1, 5, 1.4])
    if c3.button("▶ 开始第 1 步", type="primary", use_container_width=True):
        ss.step = 1
        st.rerun()

# ============================== 1. load data ==================================
elif step == 1:
    st.subheader("① 加载数据")
    st.info("**这一步**:选一个数据集、读进来,先看清它长什么样、**哪一列是要预测的 Y**(还不训练)。")
    _dskeys = list(DATASETS.keys())
    ds_choice = st.radio("选数据集", _dskeys, index=_dskeys.index(ss["dataset"]), horizontal=True,
                         format_func=lambda k: f"{DATASETS[k]['label']}({DATASETS[k]['n']:,} 分子)")
    if ds_choice != ss["dataset"]:  # switching dataset → reset choices made for the old one
        ss["dataset"] = ds_choice
        for k in ("n_sample", "xcols", "_xsrc", "eda_keep", "result"):
            ss.pop(k, None)
        st.rerun()
    d = ds_cfg()
    st.caption("**来源**:" + d["brief"])
    df = get_raw_df(ss["dataset"])
    a, b, c = st.columns(3)
    a.metric("行数 (分子)", df.shape[0]); b.metric("列数", df.shape[1]); c.metric("要预测的 Y", "logS")
    st.markdown(f"**X = 分子结构**(SMILES,列 `{d['smiles']}`);**Y = 溶解度 logS**(列 `{d['target']}`,越负越难溶)。")
    st.markdown(f"**全部 {len(df)} 行原始数据(可上下滚动看完)**:")
    st.dataframe(df, use_container_width=True, height=320)
    st.caption(f"共 {len(df)} 行 × {df.shape[1]} 列。表格内可滚动、点列头排序、右上角全屏 / 下载。")

    def _role(col):
        if col == d["target"]:
            return "✅ 标签 Y(要预测)"
        if col == d["smiles"]:
            return "🧬 X 来源:SMILES 结构"
        if "predicted" in col.lower():
            return "⚠️ 旧模型预测 — 泄漏,勿用"
        if pd.api.types.is_numeric_dtype(df[col]):
            return "数值特征(可当 X)"
        return "(辅助列)"

    st.markdown("**每列的角色**(谁是 Y、谁能当 X、哪列是坑):")
    st.dataframe(pd.DataFrame({"列名": list(df.columns), "角色": [_role(c) for c in df.columns]}),
                 hide_index=True, use_container_width=True)
    st.error("**坑:泄漏列**。任何「另一个模型对同一答案的预测」列(上面标 ⚠️)都不能当 X —— 抄答案、分数虚高。"
             "第 3 步选「📄 数据自带的列」时会自动排除它。")

    st.markdown("**🔧 可调**:用多少个分子做实验(默认全部)。")
    ss["n_sample"] = st.slider("加载的分子数量", min(200, df.shape[0]), df.shape[0],
                               int(ss.get("n_sample", df.shape[0])), 100,
                               help="调小=更快但更易过拟合;调大=更稳。换大数据集能让你看到“数据量”对效果的影响。")
    st.warning("**Risk**:数据越小越容易过拟合 → 后面靠验证集 + early stopping 挡。")
    nav()

# ============================== 2. EDA ========================================
elif step == 2:
    st.subheader("② EDA 探索 —— 摸清数据,找出哪些列和溶解度有关")
    st.info("**这一步要做什么**:建模前“摸底” —— A 目标分布;B **每列和目标的相关性**(决定选哪些列当 X);"
            "C 看各列自己的分布(偏斜/极端值 → 要不要标准化)。**这里的结论会带到第 3 步、帮你预选 X 列。**")
    Xc, yc, _s, cnames = get_features("csv6", ss["dataset"])
    tr, _, _ = partition(min(len(yc), ss.get("n_sample", len(yc))))
    edf = pd.DataFrame(Xc[tr], columns=cnames)
    edf["logS"] = yc[tr]
    st.caption(f"本页统计使用 {len(tr)} 条训练记录。调整分组比例后，第 3 步会按新的训练集重新计算选列建议。")

    st.markdown("##### A. 目标 logS 的分布")
    c1, c2 = st.columns([1.1, 1])
    with c1:
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.hist(edf["logS"], bins=40, color="#6aa3d5", edgecolor="white")
        ax.axvline(edf["logS"].mean(), color="red", ls="--", label="mean")
        ax.set_xlabel("logS (lower = less soluble)"); ax.set_ylabel("count"); ax.legend()
        st.pyplot(fig)
    with c2:
        st.dataframe(edf["logS"].describe().to_frame("logS").round(2), use_container_width=True)
        st.caption("logS = 溶解度取对数,已把跨数量级的量压平 → **Y 一般不用再标准化**。")

    st.markdown("##### B. 每列与目标的相关性(|相关| 越大越可能有用)")
    cr = (pd.DataFrame([(c, float(np.corrcoef(edf[c], edf["logS"])[0, 1])) for c in cnames],
                       columns=["列", "与logS相关性"])
          .assign(绝对值=lambda d: d["与logS相关性"].abs()).sort_values("绝对值", ascending=False))
    cc1, cc2 = st.columns(2)
    cc1.dataframe(cr[["列", "与logS相关性"]].round(3), hide_index=True, use_container_width=True)
    cc2.bar_chart(cr.set_index("列")["绝对值"], height=300)
    ss["eda_keep"] = cr.loc[cr["绝对值"] >= 0.1, "列"].tolist() or cr["列"].tolist()
    st.success(f"**结论**:和溶解度最相关的是 **{', '.join(cr['列'].head(3))}**;相关性很弱的列可不选。"
               f"→ 第 3 步会用这个结论**预选好 {len(ss['eda_keep'])} 列**(你仍可改)。")

    st.markdown("##### C. 看某一列:自己的分布 + 它和目标的关系")
    feat = st.selectbox("选一列", cnames, index=0)
    d1, d2 = st.columns(2)
    with d1:
        fig2, ax2 = plt.subplots(figsize=(5, 3))
        ax2.hist(edf[feat], bins=40, color="#9ecae1", edgecolor="white")
        ax2.set_xlabel(feat + " (raw)"); ax2.set_ylabel("count")
        st.pyplot(fig2)
        sk = float(edf[feat].skew())
        st.caption(f"偏度 skew={sk:+.1f} —— {'偏斜大 → 标准化/裁剪更重要。' if abs(sk) > 1 else '比较对称。'}")
    with d2:
        corr = float(np.corrcoef(edf[feat], edf["logS"])[0, 1])
        fig3, ax3 = plt.subplots(figsize=(5, 3))
        ax3.scatter(edf[feat], edf["logS"], s=10, alpha=0.4, color="#6aa3d5")
        ax3.set_xlabel(feat); ax3.set_ylabel("logS")
        st.pyplot(fig3)
        st.caption(f"`{feat}` 与 logS 相关 = **{corr:+.2f}**。")

    st.info("**要不要标准化?** 你的直觉对,且**取决于模型**:MLP/线性 → 必须(第 3 步做);"
            "树模型(RandomForest)→ 可不做。极端偏斜的列(如 Ipc)还要裁剪。")
    nav()

# ============================== 3. feature eng ================================
elif step == 3:
    st.subheader("③ 特征工程 —— 选哪些列作为输入 X")
    st.info("**这一步 = 你决定用哪些列作为输入 X**(拿它们去预测 Y=溶解度)。"
            "目标列 solubility 已自动排除(它是答案,不能当 X)。**勾完后,下一步会真的用这些列去算、去训练。**")
    cc1, cc2, cc3 = st.columns(3)
    _opts = ["csv6", "curated", "all"]
    _cur = ss.get("which", "csv6")
    ss["which"] = cc1.radio("候选列从哪来", _opts,
                            index=_opts.index(_cur) if _cur in _opts else 0,
                            format_func=lambda w: {"csv6": "📄 数据自带的列", "curated": "🧪 RDKit 精选 8",
                                                   "all": "🧪 RDKit 全部 ~210"}[w],
                            help="csv6=直接用 CSV 里现成的数值列(你说的那些);RDKit=从 SMILES 现算更多描述符。")
    ss["test_frac"] = cc2.slider("测试集比例", 0.05, 0.3, float(ss.get("test_frac", 0.1)), 0.05)
    ss["val_frac"] = cc3.slider("验证集比例", 0.05, 0.3, float(ss.get("val_frac", 0.1)), 0.05)
    ss["clip"] = st.checkbox("裁剪极端特征到 [-5,5](把太离谱的数值削平,挡住像 Ipc ~1e30 这种炸训练的值)",
                             value=bool(ss.get("clip", True)))

    X, y, smiles, names = working_set()
    st.markdown("##### 3a. 分子 → 数字(真实 3 个分子)")
    demo = []
    for s in smiles[:3]:
        m = Chem.MolFromSmiles(s)
        demo.append({"SMILES": s[:24], "MolWt": round(Descriptors.MolWt(m), 1),
                     "MolLogP": round(Descriptors.MolLogP(m), 2), "NumHDonors": Descriptors.NumHDonors(m),
                     "TPSA": round(Descriptors.TPSA(m), 1), "RingCount": Descriptors.RingCount(m)})
    st.dataframe(pd.DataFrame(demo), hide_index=True, use_container_width=True)
    st.caption(f"这个基础集共 **{X.shape[1]}** 个特征/column。")

    st.markdown("##### 选列依据:相关性 + RF 重要性(两个信号一起看)")
    tr, va, te = partition(len(y))
    st.caption("相关性、随机森林重要性与预选变量只使用本次训练集。")
    _imp2, order = training_importance(X[tr], y[tr])
    _corr = [float(np.corrcoef(X[tr, i], y[tr])[0, 1]) for i in range(len(names))]
    _guide = (pd.DataFrame({"feature": names, "相关性 corr": np.round(_corr, 3),
                            "RF 重要性": np.round(np.asarray(_imp2, float), 4)})
              .sort_values("RF 重要性", ascending=False).head(15))
    st.dataframe(_guide, hide_index=True, use_container_width=True)
    st.caption("**怎么用**:两者都高=强特征该留;相关性低但 RF 高=可能是非线性/交互特征,别急着删;两者都低=可不选。"
               "(相关性只看线性,RF 重要性 = 用一个小模型 RandomForest 抓非线性/交互)")

    st.markdown("##### ✅ 勾选作为 X 的列(勾的这些会被真正算出来、喂给模型)")
    source = (ss["which"], current_split(smiles))
    if ss.get("_xsrc") != source or "xcols" not in ss:
        if ss["which"] == "csv6":
            ss["xcols"] = [c for c, r in zip(names, _corr) if abs(r) >= 0.1] or list(names)
        elif len(names) <= 20:
            ss["xcols"] = list(names)
        else:
            ss["xcols"] = [names[i] for i in order[:15]]
        ss["_xsrc"] = source
        ss.result = None
    bc = st.columns([1, 1, 5])
    if bc[0].button("全选"):
        ss["xcols"] = list(names); st.rerun()
    if bc[1].button("清空"):
        ss["xcols"] = []; st.rerun()
    sel = st.multiselect("作为 X 的列(目标 solubility 不在列表里 —— 选不到是对的)", names, key="xcols")
    ss["keep_idx"] = None if (not sel or len(sel) == len(names)) else [names.index(f) for f in sel]
    if sel:
        st.success(f"**X = 你选的 {len(sel)} 列** → {', '.join(sel[:10])}{' …' if len(sel) > 10 else ''}")
    else:
        st.warning(f"一个都没选 → 暂时用全部 {len(names)} 列。")

    a, b, c = st.columns(3)
    a.metric("训练集", len(tr)); b.metric("验证集", len(va)); c.metric("测试集", len(te))
    f0 = names[0]; col0 = X[tr, 0]
    mu, sd = float(col0.mean()), float(col0.std()); sd = sd if sd else 1.0
    st.caption(f"**标准化**示例:`{f0}` 训练集均值≈{mu:.2g}、标准差≈{sd:.2g};训练集第 1 个分子 {f0}={col0[0]:.2g} → "
               f"({col0[0]:.2g}−{mu:.2g})/{sd:.2g} = {(col0[0]-mu)/sd:+.2f}。让不同量纲可比。")
    st.warning("**Risk**:标准化只能用**训练集**统计(用全量=信息泄漏)。" +
               ("**你关了裁剪 → 下一步训练可能炸。**" if not ss["clip"] else ""))
    nav(next_help="进入建模训练")

# ============================== 4. train ======================================
elif step == 4:
    st.subheader("④ 建模训练")
    st.info("**这一步要做什么**:用 PyTorch 搭一个小神经网络(MLP),教它“看特征猜 logS”。"
            "下面四项可调;点「训练」会**实时**看到误差(loss)一轮轮下降。")
    cc = st.columns(4)
    ss["hidden"] = cc[0].select_slider("每层宽度", [32, 64, 128, 256, 512], value=int(ss.get("hidden", 256)))
    ss["layers"] = cc[1].slider("隐藏层数", 1, 3, int(ss.get("layers", 2)))
    ss["lr"] = cc[2].select_slider("学习率 lr", [1e-4, 3e-4, 1e-3, 3e-3, 1e-2], value=float(ss.get("lr", 1e-3)),
                                   format_func=lambda v: f"{v:g}")
    ss["patience"] = cc[3].slider("early-stop 耐心", 5, 60, int(ss.get("patience", 30)), 5)
    ss["max_epochs"] = st.slider("训练上限轮数 (max epochs)", 20, 500, int(ss.get("max_epochs", 300)), 10,
                                 help="到这个轮数就停(和 early-stop 谁先到先停)。想在曲线压平处就停,设小一点,比如 30。")
    st.caption("注:模型会自动保存**验证集最低点那一轮**的版本(best checkpoint)—— 所以多跑不会更差,只是更慢;"
               "想更早停,调小「耐心」或「训练上限」即可。")

    X, y, smiles, names = working_set()
    keep_idx = ss.get("keep_idx")
    nfeat = len(keep_idx) if keep_idx else X.shape[1]
    used_cols = [names[i] for i in keep_idx] if keep_idx else names
    st.caption(f"**本次输入 X = 这 {nfeat} 列**:{', '.join(used_cols[:12])}{' …' if len(used_cols) > 12 else ''}")
    st.markdown(f"**模型结构**:输入 `{nfeat}` → "
                + " → ".join([f"`{ss['hidden']}+ReLU`"] * ss["layers"]) + " → `1`。"
                "优化器 Adam、损失 MSE。**为什么这么选**:数据小、特征是数值 → MLP 足够,2 层×256 是安全默认。")

    if st.button("🚀 训练这个模型", type="primary"):
        with st.status("正在训练(真在跑 PyTorch)…", expanded=True) as status:
            bar = st.progress(0.0, text="准备…")
            st.caption("📈 实时 loss 曲线 —— 两条都往下=在学;**val(橙)翘起来 = 过拟合**")
            chart_ph = st.empty()
            _hist = {"train loss": [], "val loss": []}

            def _cb(stage, **kw):
                if stage == "epoch":
                    bar.progress(min(kw["ep"] / kw["total"], 1.0),
                                 text=f"第 {kw['ep']}/{kw['total']} 轮 · train {kw['train']:.3f} · val {kw['val']:.3f}(越小越好)")
                    _hist["train loss"].append(kw["train"]); _hist["val loss"].append(kw["val"])
                    if kw["ep"] % 3 == 0 or kw["ep"] == kw["total"]:  # throttle redraws
                        chart_ph.line_chart(pd.DataFrame(_hist), height=260)

            r = P.train_eval(X, y, smiles, keep_idx=keep_idx, test_frac=ss["test_frac"], val_frac=ss["val_frac"],
                             hidden=ss["hidden"], layers=ss["layers"], lr=ss["lr"], max_epochs=ss["max_epochs"],
                             patience=ss["patience"], clip=ss["clip"], progress=_cb)
            bar.progress(1.0, text=f"训练完成,{r['epochs']} 轮后自动停。")
            status.update(label="✅ 训练完成", state="complete", expanded=False)
        r["cfg"] = dict(which=ss["which"], hidden=ss["hidden"], layers=ss["layers"], lr=ss["lr"],
                        clip=ss["clip"], test_frac=ss["test_frac"], val_frac=ss["val_frac"], topk=0)
        ss.result = r
        ss.runs.append({"split": current_split(smiles), "validation_rmse": r["validation_rmse"],
                        "数据": ss["dataset"], "记录数": len(y), "特征集": ss["which"], "特征数": r["n_features"], "宽度": ss["hidden"],
                        "层数": ss["layers"], "lr": ss["lr"], "裁剪": ss["clip"], "参数量": r["n_params"],
                        "test RMSE": round(r["test_rmse"], 3) if np.isfinite(r["test_rmse"]) else None,
                        "baseline": round(r["baseline_rmse"], 3)})

    r = ss.result
    if r is not None:
        st.markdown("**误差(loss)曲线** —— train 和 val 都该往下走;val 翘起来就是过拟合:")
        st.line_chart(pd.DataFrame(r["history"]), height=240)
        st.caption(f"跑了 {r['epochs']} 轮自动停。loss 怎么降的:每轮算误差→反向传播算梯度→Adam 朝降误差方向挪一步(步长=lr)。")
        if r["exploded"]:
            st.error("💥 训练炸了:没裁剪导致极端特征带飞。回上一步勾上「裁剪」再来。")
    else:
        st.caption("点上面「🚀 训练」开始。")
    nav(next_disabled=ss.result is None, next_help="先训练再进入评估")

# ============================== 5. evaluate ===================================
elif step == 5:
    st.subheader("⑤ 评估")
    r = ss.result
    if r is None:
        st.warning("还没训练。回第 4 步点「训练」。")
        nav()
    else:
        st.info("**这一步要做什么(high level)**:让模型预测它**从没见过**的分子(测试集),和真值比 —— "
                "看它对“新分子”到底准不准。这才是真本事。")
        st.markdown("- **logS** = 水溶解度的对数,越负越难溶。\n"
                    "- **散点**:横=真实、纵=预测,**越贴对角虚线越准**。\n"
                    "- **RMSE / MAE** = 平均差几个 logS 单位,越小越好;**和基线(瞎猜均值)比**才知道有没有用。")
        c1, c2 = st.columns([1.2, 1])
        with c1:
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.scatter(r["ytrue"], r["pred"], s=16, alpha=0.6, color="#6aa3d5")
            lim = [min(r["ytrue"].min(), r["pred"].min()) - .5, max(r["ytrue"].max(), r["pred"].max()) + .5]
            ax.plot(lim, lim, "k--", lw=1)
            ax.set_xlabel("true logS"); ax.set_ylabel("predicted logS")
            st.pyplot(fig)
        with c2:
            beat = np.isfinite(r["test_rmse"]) and r["test_rmse"] < r["baseline_rmse"]
            st.metric("test RMSE", f"{r['test_rmse']:.3f}" if np.isfinite(r["test_rmse"]) else "炸了",
                      delta=f"基线 {r['baseline_rmse']:.2f}", delta_color="off")
            st.metric("test MAE", f"{r['test_mae']:.3f}" if np.isfinite(r["test_mae"]) else "—")
            if beat:
                st.success("✅ 打过基线了")
            else:
                st.error("❌ 没打过基线")
        with st.expander("⚠️ 常见的坑"):
            st.markdown("- 特征爆炸(Ipc ~1e30)→ 训练 NaN/百万级,用裁剪挡。\n"
                        "- 过拟合:train 降 val 升 → early-stop / 减层宽 / 减特征。\n"
                        "- 数据泄漏:标准化/选特征用了测试集 → 分数虚高。\n"
                        "- 没设基线:不和“猜均值”比就不知道有没有用。")
        nav()

# ============================== 6. select =====================================
elif step == 6:
    st.subheader("⑥ 变量选择 & 模型选择")
    st.info("**这一步要做什么**:① 看哪些特征最重要(变量选择);② 把你跑过的**所有版本**放一起,挑最好的。")
    st.markdown("##### 变量选择:哪些特征最有用")
    X, y, smiles, names_all = working_set()
    tr, _, _ = partition(len(y))
    imp, order = training_importance(X[tr], y[tr])
    k = min(15, len(order))
    top = pd.DataFrame({"rank": range(1, k + 1), "feature": [names_all[i] for i in order[:k]],
                        "importance": [round(float(imp[i]), 4) for i in order[:k]]})
    cc1, cc2 = st.columns(2)
    cc1.dataframe(top, hide_index=True, use_container_width=True)
    cc2.bar_chart(top.set_index("feature")["importance"], height=360)
    st.caption("留下少量最相关的特征 → 模型更简洁、更快、更不容易过拟合(太少则信息不够)。")

    st.divider()
    st.markdown("##### 模型选择:对比你跑过的版本(每训练一次就多一行,旧的不会丢)")
    key = current_split(smiles)
    best_i = P.best_validation_run(ss.runs, key)
    if ss.runs:
        runs = pd.DataFrame(ss.runs).drop(columns=["split", "test RMSE", "baseline"], errors="ignore")
        runs.insert(0, "本次划分", [run.get("split") == key for run in ss.runs])
        runs.index += 1
        st.dataframe(runs, use_container_width=True)
    if best_i is not None:
        if st.button("按验证集误差推荐模型", type="primary"):
            b = ss.runs[best_i]
            st.success(f"推荐第 {best_i+1} 组，验证集 RMSE 为 {b['validation_rmse']:.3f}。"
                       f"配置为 {b['特征集']}，{b['特征数']} 个特征，{b['层数']}×{b['宽度']}，lr={b['lr']}。")
            st.caption("只比较相同数据和相同划分的有效结果。测试集用于最后评估。")
    else:
        st.info("本次数据划分还没有有效的验证集结果。请先在第 4 步训练模型。")
    st.warning("**Risk**:别反复盯着*测试集*调参 —— 那等于把测试集也练了。严格:用验证集调,测试集只看一次。")
    nav()

# ============================== 7. summary ====================================
elif step == 7:
    st.subheader("⑦ 总结(大白话)")
    r = ss.result
    if r is None:
        st.warning("还没训练过模型。回第 4 步跑一次。")
    else:
        beat = np.isfinite(r["test_rmse"]) and r["test_rmse"] < r["baseline_rmse"]
        ratio = r["baseline_rmse"] / r["test_rmse"] if r["test_rmse"] else 0
        st.markdown(
            "- **干了啥**:拿一批分子,教一个小模型“看分子结构,猜它溶不溶于水”。\n"
            f"- **准不准**:本次测试集 RMSE 为 **{r['test_rmse']:.2f}**;训练集均值基线为 {r['baseline_rmse']:.2f}。"
            f"基线误差 / 模型误差为 **{ratio:.1f}** {'✅' if beat else ''}。\n"
            "- **踩的坑**:有个分子指标(Ipc)会算出大得离谱的数,一开始把训练搞崩 → “能跑”不等于“算对”。\n"
            "- **下一步**:多跑几次取平均更稳、换更聪明的“分子变数字”方式、以后换更强模型;"
            "最终把目标从“溶不溶于水”换成**你流电电解液真正关心的性质**。\n"
            "- **它将来是个啥产品**:“分子→数字→模型→预测+误差”就是**流电电解液初筛工具**的雏形,可接进 ChemGraph。")
    st.caption("走完了!想换设置重走:左侧「🔄 从头开始」,或回任意一步。")
    nav(next_label="(已是最后一步)", next_disabled=True)

# --------------------------- glossary (always available) -----------------------
with st.expander("📖 术语 & 模型来历(按你的水平:跳过经典 ML,补 FM 时代)"):
    st.markdown(
        "**Foundation Model(基础模型)** — 预训练一次、再适配很多下游任务的大模型(2021 斯坦福造词)。\n\n"
        "**预训练 vs 微调** — 预训练:大数据上先学通用本领(用别人的);微调:在你的小数据上再训一点点。M1 没用到。\n\n"
        "**推理 (inference)** — 训练完拿模型对新输入算输出、不再更新权重。\n\n"
        "**表示 / embedding** — 把分子/词压成向量,相似的靠近。M1 的描述符是*手工表示*;FM 给*学出来的表示*。\n\n"
        "**GNN(图神经网络)** — 分子=原子(点)+键(边);原子与邻居“传消息”更新表示。MACE/CHGNet 都是它的演化。\n\n"
        "**等变性 (SE(3))** — 分子旋转/平移时能量不变、力随之旋转;好的 3D 模型必须懂这个对称性。\n\n"
        "**模型来历**:AlphaFold2(DeepMind 2020–21,蛋白结构)· MACE(2022,等变原子势)· "
        "CHGNet(2023,Materials Project 势)· Uni-Mol(深势科技 2023,3D 分子表示)· MatterGen(微软 2024–25,生成晶体)。")
