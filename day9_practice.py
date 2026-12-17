# День 9 — практическая лабораторная работа по Data Science
# Все вычисления воспроизводимы: random_state=42.
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_diabetes, load_wine
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             classification_report, confusion_matrix, accuracy_score)
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

OUT = Path(".")
RANDOM_STATE = 42

# 1. Корреляция и регрессия — diabetes
diabetes = load_diabetes(as_frame=True)
X, y = diabetes.data, diabetes.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=RANDOM_STATE
)

train_df = X_train.copy()
train_df["target"] = y_train
corr_pearson = train_df.corr(method="pearson")
corr_spearman = train_df.corr(method="spearman")

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(corr_pearson, cmap="coolwarm", center=0, annot=True, fmt=".2f", square=True, ax=ax)
ax.set_title("Корреляция Пирсона — diabetes (train)")
fig.tight_layout()
fig.savefig(OUT / "correlations.png", dpi=160)
plt.close(fig)

print("\\n=== ЗАДАНИЕ 1: КОРРЕЛЯЦИЯ И РЕГРЕССИЯ ===")
print("Размеры X / train / test:", X.shape, X_train.shape, X_test.shape)
print("\\nКорреляция признаков с target (Pearson):")
print(corr_pearson["target"].drop("target").sort_values(key=np.abs, ascending=False).round(3))
print("\\nКорреляция признаков с target (Spearman):")
print(corr_spearman["target"].drop("target").sort_values(key=np.abs, ascending=False).round(3))

models = {
    "OLS": LinearRegression(),
    "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    "Lasso": make_pipeline(StandardScaler(), Lasso(alpha=0.05, max_iter=10000)),
}
reg_rows = []
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    reg_rows.append({
        "model": name,
        "MAE": mean_absolute_error(y_test, pred),
        "RMSE": mean_squared_error(y_test, pred) ** 0.5,
        "R2": r2_score(y_test, pred),
    })
reg_results = pd.DataFrame(reg_rows).sort_values("RMSE")
reg_results.to_csv(OUT / "regression_results.csv", index=False)
print("\\nМетрики регрессии:")
print(reg_results.round(4).to_string(index=False))

print("\\nКоэффициенты моделей (по модулю, убывание):")
coef_frames = []
for name, model in models.items():
    if name == "OLS":
        coef = model.coef_
    elif name == "Ridge":
        coef = model.named_steps["ridge"].coef_
    else:
        coef = model.named_steps["lasso"].coef_
    coef_s = pd.Series(coef, index=X.columns)
    coef_frames.append(pd.DataFrame({"feature": X.columns, "model": name, "coefficient": coef}))
    print(name, coef_s.reindex(coef_s.abs().sort_values(ascending=False).index).round(3).to_dict())

lasso_coef = pd.Series(models["Lasso"].named_steps["lasso"].coef_, index=X.columns)
print("Обнулённые признаки Lasso:", list(lasso_coef[lasso_coef == 0].index) or "нет")
pd.concat(coef_frames).to_csv(OUT / "regression_coefficients.csv", index=False)

best_name = reg_results.iloc[0]["model"]
best_model = models[best_name]
best_pred = best_model.predict(X_test)
residuals = y_test - best_pred
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.scatter(best_pred, residuals, alpha=0.7)
ax.axhline(0, color="red", linestyle="--")
ax.set_xlabel("Предсказанное значение")
ax.set_ylabel("Остаток: факт − прогноз")
ax.set_title(f"Residual plot: {best_name}")
fig.tight_layout()
fig.savefig(OUT / "residuals.png", dpi=160)
plt.close(fig)
print("Лучшая регрессия по RMSE:", best_name)
print("Остатки: среднее =", round(float(np.mean(residuals)), 3),
      "; std =", round(float(np.std(residuals)), 3))

# 2. PCA — wine; scaler и PCA обучаются только на train
wine = load_wine(as_frame=True)
Xw, yw = wine.data, wine.target
Xw_train, Xw_test, yw_train, yw_test = train_test_split(
    Xw, yw, test_size=0.25, random_state=RANDOM_STATE, stratify=yw
)
scaler_pca = StandardScaler()
X_scaled = scaler_pca.fit_transform(Xw_train)
pca = PCA()
X_pca = pca.fit_transform(X_scaled)
ratio = pca.explained_variance_ratio_
cum = np.cumsum(ratio)
n90 = int(np.searchsorted(cum, 0.90) + 1)

print("\\n=== ЗАДАНИЕ 2: PCA ===")
print("Доля дисперсии PC1 и PC2:", np.round(ratio[:2], 4))
print("Суммарная доля PC1 + PC2:", round(float(cum[1]), 4))
print("Компонент для объяснения 90% дисперсии:", n90)
print("Первые компоненты:")
for i, (r, c) in enumerate(zip(ratio[:8], cum[:8]), start=1):
    print(f"PC{i}: {r:.4f}; cumulative: {c:.4f}")

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(np.arange(1, len(ratio)+1), ratio, marker="o", label="individual")
ax.plot(np.arange(1, len(cum)+1), cum, marker="s", label="cumulative")
ax.axhline(0.90, color="gray", linestyle="--", label="90%")
ax.set_xlabel("Главная компонента")
ax.set_ylabel("Доля объяснённой дисперсии")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "pca_scree.png", dpi=160)
plt.close(fig)

pca2 = PCA(n_components=2)
X_2d = pca2.fit_transform(X_scaled)
fig, ax = plt.subplots(figsize=(8, 6))
scatter = ax.scatter(X_2d[:, 0], X_2d[:, 1], c=yw_train, cmap="viridis",
                     alpha=0.8, edgecolor="white")
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_title("PCA: проекция wine на первые две компоненты")
ax.legend(*scatter.legend_elements(), title="Класс")
fig.tight_layout()
fig.savefig(OUT / "pca_2d.png", dpi=160)
plt.close(fig)

loadings = pd.DataFrame(pca2.components_.T, index=Xw.columns, columns=["PC1", "PC2"])
loadings.to_csv(OUT / "pca_loadings.csv")
print("Наибольшие по модулю загрузки PC1:")
print(loadings["PC1"].reindex(loadings["PC1"].abs().sort_values(ascending=False).index).head(8).round(3))
print("PC1 + PC2 объясняют:", round(float(pca2.explained_variance_ratio_.sum()), 4))

# 3. k-NN и SVM — Stratified CV, scaler внутри Pipeline
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
raw_models = {
    "k-NN raw": KNeighborsClassifier(n_neighbors=5),
    "SVM RBF raw": SVC(kernel="rbf", C=1.0, gamma="scale"),
}
print("\\n=== ЗАДАНИЕ 3: k-NN И SVM ===")
for name, model in raw_models.items():
    result = cross_validate(model, Xw_train, yw_train, cv=cv,
                            scoring=["accuracy", "f1_macro"], return_train_score=True)
    print(name, "accuracy =", round(result["test_accuracy"].mean(), 4),
          "macro-F1 =", round(result["test_f1_macro"].mean(), 4))

estimators = {
    "k-NN k=3": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3)),
    "k-NN k=5": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "k-NN k=11": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=11)),
    "SVM linear": make_pipeline(StandardScaler(), SVC(kernel="linear", C=1)),
    "SVM RBF": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1, gamma="scale")),
}
cv_rows = []
for name, estimator in estimators.items():
    score = cross_validate(estimator, Xw_train, yw_train, cv=cv,
                            scoring=["accuracy", "f1_macro"], return_train_score=True)
    cv_rows.append([
        name, score["test_accuracy"].mean(), score["test_accuracy"].std(),
        score["test_f1_macro"].mean(), score["test_f1_macro"].std(),
        score["train_f1_macro"].mean()
    ])
cv_results = pd.DataFrame(cv_rows, columns=[
    "model", "cv_accuracy_mean", "cv_accuracy_std",
    "cv_macro_f1_mean", "cv_macro_f1_std", "train_macro_f1"
])
cv_results.to_csv(OUT / "cv_results.csv", index=False)
print("\\nРезультаты Stratified 5-fold CV:")
print(cv_results.round(4).to_string(index=False))

chosen_name = cv_results.sort_values(
    ["cv_macro_f1_mean", "cv_macro_f1_std"], ascending=[False, True]
).iloc[0]["model"]
chosen = estimators[chosen_name]
chosen.fit(Xw_train, yw_train)
pred_test = chosen.predict(Xw_test)
holdout_acc = accuracy_score(yw_test, pred_test)
print("\\nВыбранная модель:", chosen_name)
print("Holdout accuracy:", round(holdout_acc, 4))
print(classification_report(yw_test, pred_test, target_names=wine.target_names))
cm = confusion_matrix(yw_test, pred_test)
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=wine.target_names, yticklabels=wine.target_names, ax=ax)
ax.set_xlabel("Предсказанный класс")
ax.set_ylabel("Истинный класс")
ax.set_title("Матрица ошибок — holdout")
fig.tight_layout()
fig.savefig(OUT / "confusion_matrix.png", dpi=160)
plt.close(fig)

# 4. k-Means — только признаки wine, без целевых меток
X_cluster = StandardScaler().fit_transform(Xw_train)
ks = range(2, 8)
inertia, silhouettes = [], []
print("\\n=== ЗАДАНИЕ 4: k-MEANS ===")
for k in ks:
    km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE)
    labels = km.fit_predict(X_cluster)
    inertia.append(km.inertia_)
    silhouettes.append(silhouette_score(X_cluster, labels))
    print(f"K={k}: inertia={km.inertia_:.2f}; silhouette={silhouettes[-1]:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(list(ks), inertia, marker="o")
axes[0].set_title("Elbow method")
axes[0].set_xlabel("Число кластеров K")
axes[0].set_ylabel("Inertia")
axes[1].plot(list(ks), silhouettes, marker="o")
axes[1].set_title("Silhouette")
axes[1].set_xlabel("Число кластеров K")
axes[1].set_ylabel("Mean silhouette")
fig.tight_layout()
fig.savefig(OUT / "elbow_silhouette.png", dpi=160)
plt.close(fig)

# Выбор K: максимум силуэта; дополнительно оцениваем локоть и интерпретируемость.
chosen_k = int(list(ks)[int(np.argmax(silhouettes))])
km = KMeans(n_clusters=chosen_k, n_init=20, random_state=RANDOM_STATE)
cluster_id = km.fit_predict(X_cluster)
profile = Xw_train.copy()
profile["cluster"] = cluster_id
cluster_profile = profile.groupby("cluster").mean()
cluster_size = profile.groupby("cluster").size()
cluster_profile.to_csv(OUT / "cluster_profile.csv")
profile.to_csv(OUT / "clustered_rows.csv", index=False)
print("\\nВыбранное K по максимальному silhouette:", chosen_k)
print("Размеры кластеров:", cluster_size.to_dict())
print("Средние признаки по кластерам:")
print(cluster_profile.round(2).to_string())
print("Общий silhouette выбранной модели:", round(float(max(silhouettes)), 4))

# README / итоговые выводы
top_corr = corr_pearson["target"].drop("target").abs().sort_values(ascending=False).head(3)
top_pc1 = loadings["PC1"].abs().sort_values(ascending=False).head(5).index.tolist()
zero_lasso = list(lasso_coef[lasso_coef == 0].index)
best_cv_row = cv_results.loc[cv_results["model"] == chosen_name].iloc[0]
readme = f"""# День 9 — итоговая лабораторная работа

## Как запустить
```bash
python -m pip install numpy pandas scipy scikit-learn matplotlib seaborn joblib
python day9_practice.py
```

## Данные и воспроизводимость
- Регрессия: `sklearn.datasets.load_diabetes`.
- PCA, классификация и кластеризация: `sklearn.datasets.load_wine`.
- `random_state=42`; test size 25%; для wine используется stratify.
- Масштабирование классификаторов находится внутри Pipeline и обучается отдельно в каждом CV-фолде.
- PCA и k-Means обучаются без использования целевых меток wine.

## Основные результаты
- Три наиболее коррелирующих с target признака diabetes по абсолютной корреляции Пирсона: {', '.join(top_corr.index)}.
- Лучшая регрессия по RMSE: **{best_name}** (RMSE={reg_results.iloc[0]['RMSE']:.3f}, MAE={reg_results.iloc[0]['MAE']:.3f}, R²={reg_results.iloc[0]['R2']:.3f}).
- Нулевые коэффициенты Lasso: {', '.join(zero_lasso) if zero_lasso else 'нет'}.
- Для объяснения 90% дисперсии PCA требуется **{n90} компонент**; первые две объясняют {cum[1]:.1%}.
- Наибольшие по модулю загрузки PC1: {', '.join(top_pc1)}.
- Лучшая конфигурация по среднему CV macro-F1: **{chosen_name}** (macro-F1={best_cv_row['cv_macro_f1_mean']:.4f}, std={best_cv_row['cv_macro_f1_std']:.4f}); holdout accuracy={holdout_acc:.4f}.
- Для k-Means выбрано K={chosen_k} по максимальному silhouette среди K=2..7 (silhouette={max(silhouettes):.4f}); размеры кластеров: {cluster_size.to_dict()}.

## Интерпретация и ограничения
- Корреляция показывает статистическую связь, но не доказывает причинность.
- R² не показывает структуру ошибок: residual plot нужен для поиска систематических паттернов и неодинаковой дисперсии.
- PCA сжимает данные; при переходе к двум компонентам теряется часть дисперсии и информации.
- CV оценивает устойчивость на обучающей части; holdout используется для однократной финальной проверки.
- Inertia уменьшается с ростом K, поэтому число кластеров нельзя выбирать только по ней. Silhouette — дополнительный критерий, а предметный смысл профилей требует отдельной проверки.
- Кластеры не следует автоматически отождествлять с истинными классами wine.
- Diabetes и wine — учебные наборы; результаты не предназначены для медицинской диагностики или решений о реальных людях.

## Файлы результатов
Графики: `correlations.png`, `residuals.png`, `pca_scree.png`, `pca_2d.png`, `confusion_matrix.png`, `elbow_silhouette.png`.
Таблицы: `regression_results.csv`, `regression_coefficients.csv`, `pca_loadings.csv`, `cv_results.csv`, `cluster_profile.csv`, `clustered_rows.csv`.
"""
(OUT / "README.md").write_text(readme, encoding="utf-8")
print("\\nREADME создан.")
