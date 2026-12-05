"""HW3 - Inteligencia Computacional Aplicada (TI0175).

Classificacao da qualidade do Wine Quality em tres faixas (baixa 3-5, media 6,
alta 7-9) com regressao logistica multinomial, KNN e SVM-RBF.

Execucao, a partir da raiz do projeto:
    python src/run_hw3.py

Todas as tabelas e figuras usadas no artigo sao geradas por este script.
"""
from pathlib import Path
import argparse
import hashlib
import itertools
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from sklearn import __version__ as sklearn_version
from sklearn.dummy import DummyClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, cohen_kappa_score,
                             confusion_matrix, f1_score)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["fixed acidity", "volatile acidity", "citric acid", "residual sugar",
            "chlorides", "free sulfur dioxide", "total sulfur dioxide", "density",
            "pH", "sulphates", "alcohol"]
NAMES = ["Baixa", "Média", "Alta"]
MODELS = ["Logistica", "KNN", "SVM-RBF"]
LABEL = {"Logistica": "Logística", "KNN": "KNN", "SVM-RBF": "SVM-RBF",
         "Majoritario": "Majoritário"}
SEED = 42
N_BOOT = 5000


# ---------------------------------------------------------------- dados
def load_data(folder):
    frames, hashes = [], {}
    for kind, n in [("red", 1599), ("white", 4898)]:
        path = folder / f"winequality-{kind}.csv"
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        d = pd.read_csv(path, sep=";")
        if list(d.columns) != FEATURES + ["quality"]:
            raise ValueError(f"Colunas inesperadas em {path.name}")
        if len(d) != n or not np.isfinite(d.to_numpy(float)).all():
            raise ValueError(f"Conteudo inesperado em {path.name}")
        d["tipo"] = kind
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["classe"] = np.select([df.quality <= 5, df.quality == 6], [0, 1], default=2)
    return df, hashes


def split_data(X, y):
    """Teste externo (~20%) e 5 folds internos, estratificados e agrupados.

    Linhas com os mesmos 11 preditores formam um grupo e nunca ficam em
    particoes ou folds diferentes.
    """
    groups = pd.util.hash_pandas_object(X, index=False).to_numpy()
    tr, te = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
                  .split(X, y, groups))
    assert not set(groups[tr]) & set(groups[te])
    cv = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + 1)
              .split(X.iloc[tr], y[tr], groups[tr]))
    for a, b in cv:
        assert not set(groups[tr][a]) & set(groups[tr][b])
    return tr, te, cv, groups


def specs():
    return {
        "Logistica": (Pipeline([("scale", StandardScaler()),
                                ("select", SelectKBest(f_classif)),
                                ("model", LogisticRegression(max_iter=3000, solver="lbfgs"))]),
                      {"select__k": [3, 6, 9, 11], "model__C": [.01, .1, 1, 10, 100]}),
        "KNN": (Pipeline([("scale", StandardScaler()), ("model", KNeighborsClassifier())]),
                {"model__n_neighbors": [3, 5, 9, 15, 25, 41],
                 "model__weights": ["uniform", "distance"]}),
        "SVM-RBF": (Pipeline([("scale", StandardScaler()), ("model", SVC(kernel="rbf"))]),
                    {"model__C": [.1, 1, 10, 100], "model__gamma": ["scale", .01, .1, 1]}),
    }


# ---------------------------------------------------------- estatistica
def holm(p):
    order = np.argsort(p)
    adj, last = np.empty(len(p)), 0.0
    for i, j in enumerate(order):
        last = max(last, (len(p) - i) * p[j])
        adj[j] = min(1.0, last)
    return adj


def mcnemar(preds, y):
    rows = []
    for a, b in itertools.combinations(MODELS, 2):
        ca, cb = preds[a] == y, preds[b] == y
        n01, n10 = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
        p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
        rows.append({"modelo_A": a, "modelo_B": b, "A_certo_B_errado": n01,
                     "A_errado_B_certo": n10, "p": float(p)})
    for r, p in zip(rows, holm([r["p"] for r in rows])):
        r["p_holm"] = float(p)
    return pd.DataFrame(rows)


def bootstrap_grupos(preds, y, groups):
    """Diferencas de acuracia A-B por bootstrap pareado de grupos do teste."""
    _, idx = np.unique(groups, return_inverse=True)
    size = np.bincount(idx)
    hits = {m: np.bincount(idx, weights=(preds[m] == y).astype(float)) for m in MODELS}
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(size), size=(N_BOOT, len(size)))
    n = size[draws].sum(axis=1)
    acc = {m: hits[m][draws].sum(axis=1) / n for m in MODELS}
    pairs = list(itertools.combinations(MODELS, 2))
    alpha = 0.05 / len(pairs)
    rows = []
    for a, b in pairs:
        d = acc[a] - acc[b]
        rows.append({"modelo_A": a, "modelo_B": b,
                     "delta": float(np.mean(preds[a] == y) - np.mean(preds[b] == y)),
                     "ic95_inf": float(np.quantile(d, .025)),
                     "ic95_sup": float(np.quantile(d, .975)),
                     "ic_bonf_inf": float(np.quantile(d, alpha / 2)),
                     "ic_bonf_sup": float(np.quantile(d, 1 - alpha / 2)),
                     "n_grupos": int(len(size))})
    return pd.DataFrame(rows)


# --------------------------------------------------------------- saidas
def tex(x, d=3):
    s = f"{abs(x):.{d}f}".replace(".", "{,}")
    return f"$-${s}" if round(x, d) < 0 else s


def config_text(name, p):
    if name == "Logistica":
        return f"$p={p['select__k']}$, $C={p['model__C']:g}$".replace(".", "{,}")
    if name == "KNN":
        w = "distância" if p["model__weights"] == "distance" else "uniforme"
        return f"$K={p['model__n_neighbors']}$, {w}"
    g = p["model__gamma"]
    g = r"\mathrm{scale}" if g == "scale" else f"{g:g}".replace(".", "{,}")
    return f"$C={p['model__C']:g}$, $\\gamma={g}$".replace("0.", "0{,}")


def write_tables(out, y, tr, te, summary, params, mc, boot):
    t = []
    t += [r"\begin{table}[!t]", r"\centering", r"\caption{Distribuição das classes por partição.}",
          r"\label{tab:classes}", r"\begin{tabular}{lrrrr}", r"\toprule",
          r"Classe & Notas & Treino & Teste & Total \\", r"\midrule"]
    for c, (name, notas) in enumerate(zip(NAMES, ["3--5", "6", "7--9"])):
        t.append(f"{name} & {notas} & {sum(y[tr] == c)} & {sum(y[te] == c)} & {sum(y == c)} \\\\")
    t += [r"\midrule", f"Total & & {len(tr)} & {len(te)} & {len(y)} \\\\",
          r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out / "tab_classes.tex").write_text("\n".join(t), encoding="utf-8")

    t = [r"\begin{table}[!t]", r"\centering",
         r"\caption{Configurações selecionadas na validação cruzada (média $\pm$ desvio padrão nos cinco folds).}",
         r"\label{tab:cv}", r"\begin{tabular}{llrr}", r"\toprule",
         r"Modelo & Configuração & F1$_\mathrm{m}$ CV & Acurácia CV \\", r"\midrule"]
    for m in MODELS:
        p = params[m]
        t.append(f"{LABEL[m]} & {config_text(m, p['parametros'])} & "
                 f"{tex(p['f1_macro_cv'])} $\\pm$ {tex(p['f1_macro_cv_dp'])} & "
                 f"{tex(p['acuracia_cv'])} $\\pm$ {tex(p['acuracia_cv_dp'])} \\\\")
    t += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out / "tab_cv.tex").write_text("\n".join(t), encoding="utf-8")

    t = [r"\begin{table}[!t]", r"\centering", r"\caption{Desempenho no conjunto de teste ($n=1299$).}",
         r"\label{tab:resultados}", r"\begin{tabular}{lrrrr}", r"\toprule",
         r"Modelo & Acurácia & F1$_\mathrm{m}$ & Acur. bal. & $\kappa_w$ \\", r"\midrule"]
    for r in summary:
        t.append(f"{LABEL[r['modelo']]} & {tex(r['acuracia'])} & {tex(r['f1_macro'])} & "
                 f"{tex(r['acuracia_balanceada'])} & {tex(r['kappa_quadratico'])} \\\\")
    t += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out / "tab_resultados.tex").write_text("\n".join(t), encoding="utf-8")

    short = {"Logistica": "RL", "KNN": "KNN", "SVM-RBF": "SVM"}
    t = [r"\begin{table}[!t]", r"\centering",
         r"\caption{Comparação pareada no teste: McNemar exato (Holm) e IC da diferença de acurácia "
         r"por bootstrap de grupos (pontos percentuais, ajuste de Bonferroni).}",
         r"\label{tab:testes}", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lrrrrr}", r"\toprule",
         r"Par A--B & $n_{10}$ & $n_{01}$ & $p_\mathrm{Holm}$ & $\Delta$ & IC ajustado \\", r"\midrule"]
    for (_, r), (_, b) in zip(mc.iterrows(), boot.iterrows()):
        t.append(f"{short[r.modelo_A]}--{short[r.modelo_B]} & {r.A_certo_B_errado} & "
                 f"{r.A_errado_B_certo} & {tex(r.p_holm, 3)} & {tex(100 * b.delta, 2)} & "
                 f"[{tex(100 * b.ic_bonf_inf, 2)}; {tex(100 * b.ic_bonf_sup, 2)}] \\\\")
    t += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out / "tab_testes.tex").write_text("\n".join(t), encoding="utf-8")


def plot_confusions(cms, path):
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.45), layout="constrained")
    vmax = max(cm.max() for cm in cms.values())
    for ax, (name, cm) in zip(axes, cms.items()):
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=vmax)
        for i, j in np.ndindex(cm.shape):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > .55 * vmax else "black")
        ax.set(xticks=range(3), yticks=range(3), xticklabels=NAMES, yticklabels=NAMES,
               xlabel="Classe prevista")
        ax.set_title(LABEL[name], fontsize=9)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Classe real")
    fig.colorbar(im, ax=axes, shrink=.85, label="Contagem")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_cv(out, path):
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.3), layout="constrained", sharey=True)
    cfg = [("Logistica", "param_model__C", "param_select__k", "$C$", "$p$", True),
           ("KNN", "param_model__n_neighbors", "param_model__weights", "$K$", "pesos", False),
           ("SVM-RBF", "param_model__C", "param_model__gamma", "$C$", r"$\gamma$", True)]
    marks = ["o", "s", "^", "D"]
    for ax, (m, xcol, gcol, xl, lt, logx) in zip(axes, cfg):
        cv = pd.read_csv(out / f"cv_{m}.csv")
        for k, (g, sub) in enumerate(cv.groupby(gcol, sort=False)):
            sub = sub.sort_values(xcol)
            lab = {"uniform": "uniforme", "distance": "distância"}.get(str(g), str(g))
            lab = lab.replace(".", ",")
            ax.plot(sub[xcol].astype(float), sub.mean_test_f1_macro, marker=marks[k % 4],
                    ms=3, lw=1, label=lab)
        best = cv.loc[cv.rank_test_f1_macro.idxmin()]
        ax.scatter(float(best[xcol]), best.mean_test_f1_macro, s=70, facecolors="none",
                   edgecolors="black", zorder=5)
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel(xl)
        ax.set_title(LABEL[m], fontsize=9)
        ax.grid(axis="y", alpha=.25)
        ax.legend(title=lt, frameon=False, fontsize=6.5, title_fontsize=7)
    axes[0].set_ylabel("F1 macro médio (CV)")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------- principal
def run(n_jobs):
    data_dir, out, art = ROOT / "data", ROOT / "results", ROOT / "artigo"
    out.mkdir(exist_ok=True)
    (art / "figuras").mkdir(parents=True, exist_ok=True)
    df, hashes = load_data(data_dir)
    X, y = df[FEATURES], df.classe.to_numpy()
    tr, te, cv, groups = split_data(X, y)
    Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y[tr], y[te]

    part = df[["tipo", "quality", "classe"]].copy()
    part["particao"] = "treino"
    part.loc[te, "particao"] = "teste"
    part["fold_validacao"] = -1
    for k, (_, b) in enumerate(cv, start=1):
        part.loc[tr[b], "fold_validacao"] = k
    part.to_csv(out / "particoes.csv", index_label="id")
    pd.crosstab([df.quality], [df.tipo]).to_csv(out / "distribuicao_notas_tipo.csv")
    pd.crosstab(df.classe.map(dict(enumerate(NAMES))), part.particao).to_csv(
        out / "distribuicao_classes.csv")

    models, params = {"Majoritario": DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)}, {}
    for name, (est, grid) in specs().items():
        print(f"Ajustando {name}...", flush=True)
        gs = GridSearchCV(est, grid, scoring={"f1_macro": "f1_macro", "accuracy": "accuracy"},
                          refit="f1_macro", cv=cv, n_jobs=n_jobs, error_score="raise",
                          return_train_score=True)
        gs.fit(Xtr, ytr)
        res = pd.DataFrame(gs.cv_results_)
        res.drop(columns="params").to_csv(out / f"cv_{name}.csv", index=False)
        i = gs.best_index_
        params[name] = {"parametros": gs.best_params_,
                        "f1_macro_cv": float(res.mean_test_f1_macro[i]),
                        "f1_macro_cv_dp": float(res.std_test_f1_macro[i]),
                        "acuracia_cv": float(res.mean_test_accuracy[i]),
                        "acuracia_cv_dp": float(res.std_test_accuracy[i]),
                        "acuracia_treino": float(gs.best_estimator_.score(Xtr, ytr))}
        models[name] = gs.best_estimator_
        print(f"  {gs.best_params_}  F1m CV={params[name]['f1_macro_cv']:.4f}", flush=True)

    rl = models["Logistica"]
    keep = rl.named_steps["select"].get_support()
    sel = [f for f, k in zip(FEATURES, keep) if k]
    params["Logistica"]["preditores"] = sel
    coef = pd.DataFrame(rl.named_steps["model"].coef_.T, index=sel, columns=NAMES)
    coef.to_csv(out / "coeficientes_logistica.csv")
    fscore = pd.Series(rl.named_steps["select"].scores_, index=FEATURES).sort_values(ascending=False)
    fscore.to_csv(out / "escore_F_treino.csv", header=["F"])

    summary, preds, cms = [], {}, {}
    for name, est in models.items():
        p = est.predict(Xte)
        preds[name] = p
        cm = confusion_matrix(yte, p, labels=[0, 1, 2])
        pd.DataFrame(cm, index=NAMES, columns=NAMES).to_csv(out / f"confusao_{name}.csv",
                                                            index_label="real/prevista")
        pd.DataFrame(classification_report(yte, p, labels=[0, 1, 2], target_names=NAMES,
                                           output_dict=True, zero_division=0)).T.to_csv(
            out / f"relatorio_{name}.csv")
        summary.append({"modelo": name, "acuracia": accuracy_score(yte, p),
                        "f1_macro": f1_score(yte, p, average="macro", zero_division=0),
                        "acuracia_balanceada": balanced_accuracy_score(yte, p),
                        "kappa_quadratico": cohen_kappa_score(yte, p, weights="quadratic"),
                        "acertos": int((p == yte).sum())})
        if name in MODELS:
            cms[name] = cm
    pd.DataFrame(summary).to_csv(out / "metricas_teste.csv", index=False)
    pd.DataFrame({"id": te, "real": yte, **preds}).to_csv(out / "previsoes_teste.csv", index=False)

    mc = mcnemar(preds, yte)
    mc.to_csv(out / "mcnemar.csv", index=False)
    boot = bootstrap_grupos(preds, yte, groups[te])
    boot.to_csv(out / "bootstrap_diferencas.csv", index=False)

    plot_confusions(cms, art / "figuras" / "confusoes.pdf")
    plot_cv(out, art / "figuras" / "validacao.pdf")
    write_tables(art, y, tr, te, summary, params, mc, boot)

    meta = {"seed": SEED, "n": len(df), "n_treino": len(tr), "n_teste": len(te),
            "grupos_total": int(len(np.unique(groups))),
            "grupos_teste": int(len(np.unique(groups[te]))),
            "linhas_repetidas_alem_da_primeira": int(X.duplicated().sum()),
            "sha256": hashes, "sklearn": sklearn_version, "n_bootstrap": N_BOOT,
            "modelos": params}
    (out / "metadados.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    print(pd.DataFrame(summary).to_string(index=False))
    print(mc.to_string(index=False))
    print(boot.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-jobs", type=int, default=2)
    run(ap.parse_args().n_jobs)
