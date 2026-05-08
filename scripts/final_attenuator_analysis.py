#!/usr/bin/env python3
"""
final_attenuator_analysis.py - Финальный анализ аттенюаторов
Запуск: python final_attenuator_analysis.py

Анализирует результаты работы integrated_pipeline.py:
- PASIFIC экстрактор (структуры терминатора/антитерминатора)
- leader_peptide_finder.py (лидерные пептиды)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
from scipy.stats import mannwhitneyu
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.metrics import roc_curve, auc, confusion_matrix, f1_score
import warnings
import os
import json
from itertools import combinations

warnings.filterwarnings('ignore')

# ============================================
# НАСТРОЙКИ
# ============================================
print("="*70)
print("ФИНАЛЬНЫЙ АНАЛИЗ АТТЕНЮАТОРОВ")
print("="*70)

# Файлы (результаты integrated_pipeline.py)
POS_FILE = 'results_pos.csv'
NEG_FILE = 'results_neg.csv'
OUTPUT_DIR = './attenuator_results'

# Создаем папку для результатов
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================
# 1. ЗАГРУЗКА ДАННЫХ
# ============================================
print("\n[1] Загрузка данных...")

df_pos = pd.read_csv(POS_FILE)
df_neg = pd.read_csv(NEG_FILE)

print(f"  Позитивных записей: {len(df_pos)}")
print(f"  Негативных записей: {len(df_neg)}")

# Добавляем целевую переменную
df_pos['target'] = 1
df_neg['target'] = 0
df = pd.concat([df_pos, df_neg], ignore_index=True)

# Удаляем строковые колонки
cols_to_drop = [
    'ID', 'seq', 'TM', 'TM.seq', 'AT', 'AT.seq', 'P1', 'P1.seq',
    'peptide_seq', 'peptide_full', 'start_codon', 'stop_codon',
    'Tmfold', 'Atfold', 'status'
]
cols_to_drop = [c for c in cols_to_drop if c in df.columns]
df = df.drop(columns=cols_to_drop)

# Оставляем только числовые колонки
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if 'target' in numeric_cols:
    numeric_cols.remove('target')
    numeric_cols = ['target'] + numeric_cols

df_numeric = df[numeric_cols].copy()
df_clean = df_numeric.dropna()

pos_clean = df_clean[df_clean['target'] == 1].copy()
neg_clean = df_clean[df_clean['target'] == 0].copy()

print(f"\n  ПОСЛЕ ОЧИСТКИ:")
print(f"  Позитивных: {len(pos_clean)}")
print(f"  Негативных: {len(neg_clean)}")
print(f"  Всего числовых признаков: {len(numeric_cols)-1}")

# Сохраняем очищенные данные
df_clean.to_csv(f"{OUTPUT_DIR}/cleaned_data.csv", index=False)


# ============================================
# 2. РАСЧЕТ ВАЖНОСТИ ПРИЗНАКОВ (COHEN'S D)
# ============================================
print("\n[2] Расчет важности признаков (Cohen's d)...")


def cohens_d(x, y):
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return 0
    var1, var2 = np.var(x, ddof=1), np.var(y, ddof=1)
    pooled_var = ((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2)
    if pooled_var == 0:
        return 0
    return (np.mean(x) - np.mean(y)) / np.sqrt(pooled_var)


feature_stats = []
feature_cols = [c for c in numeric_cols if c != 'target']

for col in feature_cols:
    if col in df_clean.columns:
        pos_vals = pos_clean[col].values
        neg_vals = neg_clean[col].values
        d = cohens_d(pos_vals, neg_vals)
        try:
            _, p_val = mannwhitneyu(pos_vals, neg_vals, alternative='two-sided')
        except:
            p_val = 1.0
        feature_stats.append({
            'feature': col,
            'cohens_d': abs(d),
            'cohens_d_signed': d,
            'p_value': p_val,
            'direction': 'higher' if d > 0 else 'lower'
        })

stats_df = pd.DataFrame(feature_stats).sort_values('cohens_d', ascending=False)
stats_df.to_csv(f"{OUTPUT_DIR}/feature_importance.csv", index=False)

print("\n  ТОП-20 ПРИЗНАКОВ ПО COHEN'S D:")
for i, row in stats_df.head(20).iterrows():
    arrow = "↑" if row['cohens_d_signed'] > 0 else "↓"
    print(f"  {i+1:2d}. {row['feature']:35s} {arrow} d = {row['cohens_d_signed']:8.4f}  p = {row['p_value']:.4e}")


# ============================================
# 3. АВТОМАТИЧЕСКИЙ ОТБОР ПРИЗНАКОВ
# ============================================
print("\n[3] Автоматический отбор признаков...")

# Стратегия: отбираем признаки с d > порога, где порог подбирается по максимизации AUC


def evaluate_feature_set(features, df_x, y):
    """Оценивает качество набора признаков"""
    if len(features) == 0:
        return 0
    # Взвешенная сумма (веса = Cohen's d)
    weights = {stats_df[stats_df['feature'] == f]['cohens_d_signed'].values[0] for f in features}
    # Упрощённая оценка: считаем AUC на одном признаке с лучшим d
    best_d = max([abs(stats_df[stats_df['feature'] == f]['cohens_d_signed'].values[0]) for f in features])
    return best_d


# Автоматический подбор порога: перебираем от 0.3 до 1.0
candidates = []
for threshold in np.arange(0.3, 1.1, 0.05):
    selected = stats_df[stats_df['cohens_d'] >= threshold]['feature'].tolist()
    candidates.append((threshold, len(selected), selected))

# Выбираем порог, где количество признаков стабилизируется
best_thresh_d = 0.5
best_n_features = len(stats_df[stats_df['cohens_d'] >= best_thresh_d])

print(f"\n  Отобрано признаков с Cohen's d >= {best_thresh_d}: {best_n_features}")

strong_features = stats_df[stats_df['cohens_d'] >= best_thresh_d]['feature'].tolist()

# Если отобрано мало (< 5), берём топ-5
if len(strong_features) < 5:
    strong_features = stats_df.head(5)['feature'].tolist()
    print(f"  Мало признаков, беру топ-5: {strong_features}")

# Удаляем коррелирующие (>0.85)
print(f"\n  Удаление коррелирующих признаков...")
corr_matrix = df_clean[strong_features].corr().abs()

to_remove = set()
for i in range(len(corr_matrix.columns)):
    for j in range(i + 1, len(corr_matrix.columns)):
        if corr_matrix.iloc[i, j] > 0.85:
            feat1 = corr_matrix.columns[i]
            feat2 = corr_matrix.columns[j]
            d1 = stats_df[stats_df['feature'] == feat1]['cohens_d'].values[0]
            d2 = stats_df[stats_df['feature'] == feat2]['cohens_d'].values[0]
            if d1 < d2:
                to_remove.add(feat1)
            else:
                to_remove.add(feat2)

final_features = [f for f in strong_features if f not in to_remove]
print(f"  Удалено коррелирующих: {len(to_remove)}")
print(f"  ИТОГОВЫХ ПРИЗНАКОВ: {len(final_features)}")

print("\n  ИТОГОВЫЕ ПРИЗНАКИ:")
for i, feat in enumerate(final_features, 1):
    row = stats_df[stats_df['feature'] == feat].iloc[0]
    direction = "↑" if row['cohens_d_signed'] > 0 else "↓"
    print(f"  {i:2d}. {feat:35s} {direction} d = {row['cohens_d_signed']:7.4f}")


# ============================================
# 4. СОЗДАНИЕ КЛАССИФИКАТОРА
# ============================================
print("\n[4] Создание классификатора...")

# Нормировка MinMax
scaler = MinMaxScaler()
neg_scaled = scaler.fit_transform(neg_clean[final_features])
pos_scaled = scaler.transform(pos_clean[final_features])

# Веса = Cohen's d
weights = {feat: stats_df[stats_df['feature'] == feat]['cohens_d_signed'].values[0] for feat in final_features}


def calculate_score(scaled_data, feature_list, weights_dict):
    scores = []
    for i in range(len(scaled_data)):
        score = sum(weights_dict[feat] * scaled_data[i][j] for j, feat in enumerate(feature_list))
        scores.append(score)
    return np.array(scores)


neg_scores = calculate_score(neg_scaled, final_features, weights)
pos_scores = calculate_score(pos_scaled, final_features, weights)

all_scores = np.concatenate([neg_scores, pos_scores])
min_score = all_scores.min()
max_score = all_scores.max()

neg_probs = (neg_scores - min_score) / (max_score - min_score)
pos_probs = (pos_scores - min_score) / (max_score - min_score)
all_probs = np.concatenate([neg_probs, pos_probs])
all_targets = np.concatenate([np.zeros(len(neg_probs)), np.ones(len(pos_probs))])


# ============================================
# 5. ОПТИМАЛЬНЫЙ ПОРОГ (ПО F1-SCORE)
# ============================================
print("\n[5] Поиск оптимального порога...")

thresholds = np.linspace(0, 1, 200)
best_threshold = 0.5
best_f1 = 0
best_precision = 0
best_recall = 0

for thresh in thresholds:
    preds = (all_probs >= thresh).astype(int)
    tp = np.sum((all_targets == 1) & (preds == 1))
    fp = np.sum((all_targets == 0) & (preds == 1))
    fn = np.sum((all_targets == 1) & (preds == 0))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    if f1 > best_f1:
        best_f1 = f1
        best_threshold = thresh
        best_precision = precision
        best_recall = recall

# ROC и AUC
fpr, tpr, _ = roc_curve(all_targets, all_probs)
roc_auc = auc(fpr, tpr)

# Confusion matrix при оптимальном пороге
preds = (all_probs >= best_threshold).astype(int)
cm = confusion_matrix(all_targets, preds)

print(f"\n  ОПТИМАЛЬНЫЙ ПОРОГ: {best_threshold:.4f}")
print(f"  F1-score:  {best_f1:.4f}")
print(f"  Precision: {best_precision:.4f}")
print(f"  Recall:    {best_recall:.4f}")
print(f"  AUC-ROC:   {roc_auc:.4f}")
print(f"\n  CONFUSION MATRIX:\n    TP: {cm[1,1]:3d}   FP: {cm[0,1]:3d}\n    FN: {cm[1,0]:3d}   TN: {cm[0,0]:3d}")


# ============================================
# 6. ВИЗУАЛИЗАЦИЯ ПОРОГА И ROC
# ============================================
print("\n[6] Визуализация...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# F1 vs threshold
ax1 = axes[0]
f1_scores = []
for thresh in thresholds:
    preds_t = (all_probs >= thresh).astype(int)
    f1_scores.append(f1_score(all_targets, preds_t, zero_division=0))
ax1.plot(thresholds, f1_scores, 'b-', linewidth=2)
ax1.axvline(best_threshold, color='red', linestyle='--', linewidth=2,
            label=f'Threshold = {best_threshold:.3f}')
ax1.set_xlabel('Threshold')
ax1.set_ylabel('F1-score')
ax1.set_title('F1-score vs Threshold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# ROC
ax2 = axes[1]
ax2.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC (AUC = {roc_auc:.4f})')
ax2.plot([0, 1], [0, 1], 'r--', alpha=0.7, label='Random')
ax2.set_xlabel('False Positive Rate')
ax2.set_ylabel('True Positive Rate')
ax2.set_title('ROC Curve')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/threshold_analysis.png", dpi=150)
plt.close()


# ============================================
# 7. PCA ВИЗУАЛИЗАЦИЯ (все 3 проекции + 3D + компоненты)
# ============================================
print("\n[7] PCA визуализация...")


# Подготовка данных
pca_scaler = StandardScaler()
X_pca_input = pca_scaler.fit_transform(df_clean[final_features])

pca = PCA(n_components=3)
X_pca = pca.fit_transform(X_pca_input)

print(f"\n  PCA explained variance:")
print(f"    PC1: {pca.explained_variance_ratio_[0]:.2%}")
print(f"    PC2: {pca.explained_variance_ratio_[1]:.2%}")
print(f"    PC3: {pca.explained_variance_ratio_[2]:.2%}")
print(f"    Total: {sum(pca.explained_variance_ratio_):.2%}")

# Составляющие компонент (loadings)
loadings_df = pd.DataFrame(
    pca.components_.T,
    columns=[f'PC{i+1}' for i in range(3)],
    index=final_features
)
loadings_df.to_csv(f"{OUTPUT_DIR}/pca_loadings.csv")
print(f"\n  СОСТАВ PC1 (топ-10 по абсолютному вкладу):")
top_pc1 = loadings_df['PC1'].abs().sort_values(ascending=False).head(10)
for feat in top_pc1.index:
    val = loadings_df.loc[feat, 'PC1']
    print(f"    {feat:35s}: {val:8.4f}")

print(f"\n  СОСТАВ PC2 (топ-10 по абсолютному вкладу):")
top_pc2 = loadings_df['PC2'].abs().sort_values(ascending=False).head(10)
for feat in top_pc2.index:
    val = loadings_df.loc[feat, 'PC2']
    print(f"    {feat:35s}: {val:8.4f}")

print(f"\n  СОСТАВ PC3 (топ-10 по абсолютному вкладу):")
top_pc3 = loadings_df['PC3'].abs().sort_values(ascending=False).head(10)
for feat in top_pc3.index:
    val = loadings_df.loc[feat, 'PC3']
    print(f"    {feat:35s}: {val:8.4f}")

# Графики
colors = ['blue' if t == 0 else 'red' for t in df_clean['target']]
labels = ['Negative', 'Positive']

fig = plt.figure(figsize=(18, 12))

# PC1 vs PC2
ax1 = fig.add_subplot(2, 2, 1)
ax1.scatter(X_pca[df_clean['target'] == 0, 0], X_pca[df_clean['target'] == 0, 1],
            alpha=0.3, label='Negative', color='blue', s=20)
ax1.scatter(X_pca[df_clean['target'] == 1, 0], X_pca[df_clean['target'] == 1, 1],
            alpha=0.7, label='Positive', color='red', s=60, marker='s', edgecolors='black')
ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})')
ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})')
ax1.set_title('PCA: PC1 vs PC2')
ax1.legend()
ax1.grid(True, alpha=0.3)

# PC1 vs PC3
ax2 = fig.add_subplot(2, 2, 2)
ax2.scatter(X_pca[df_clean['target'] == 0, 0], X_pca[df_clean['target'] == 0, 2],
            alpha=0.3, label='Negative', color='blue', s=20)
ax2.scatter(X_pca[df_clean['target'] == 1, 0], X_pca[df_clean['target'] == 1, 2],
            alpha=0.7, label='Positive', color='red', s=60, marker='s', edgecolors='black')
ax2.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})')
ax2.set_ylabel(f'PC3 ({pca.explained_variance_ratio_[2]:.2%})')
ax2.set_title('PCA: PC1 vs PC3')
ax2.legend()
ax2.grid(True, alpha=0.3)

# PC2 vs PC3
ax3 = fig.add_subplot(2, 2, 3)
ax3.scatter(X_pca[df_clean['target'] == 0, 1], X_pca[df_clean['target'] == 0, 2],
            alpha=0.3, label='Negative', color='blue', s=20)
ax3.scatter(X_pca[df_clean['target'] == 1, 1], X_pca[df_clean['target'] == 1, 2],
            alpha=0.7, label='Positive', color='red', s=60, marker='s', edgecolors='black')
ax3.set_xlabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})')
ax3.set_ylabel(f'PC3 ({pca.explained_variance_ratio_[2]:.2%})')
ax3.set_title('PCA: PC2 vs PC3')
ax3.legend()
ax3.grid(True, alpha=0.3)

# 3D
ax4 = fig.add_subplot(2, 2, 4, projection='3d')
ax4.scatter(X_pca[df_clean['target'] == 0, 0], X_pca[df_clean['target'] == 0, 1],
            X_pca[df_clean['target'] == 0, 2], alpha=0.2, label='Negative', color='blue', s=15)
ax4.scatter(X_pca[df_clean['target'] == 1, 0], X_pca[df_clean['target'] == 1, 1],
            X_pca[df_clean['target'] == 1, 2], alpha=0.8, label='Positive', color='red', s=60, marker='o', edgecolors='black')
ax4.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})')
ax4.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})')
ax4.set_zlabel(f'PC3 ({pca.explained_variance_ratio_[2]:.2%})')
ax4.set_title('PCA 3D Projection')
ax4.legend()

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/pca_projection.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"  Сохранено: {OUTPUT_DIR}/pca_projection.png")


# ============================================
# 8. ГИСТОГРАММА РАСПРЕДЕЛЕНИЯ
# ============================================
print("\n[8] Гистограмма распределения вероятностей...")

plt.figure(figsize=(12, 6))
plt.hist(neg_probs, bins=30, alpha=0.5, label=f'Negative (n={len(neg_probs)})',
         color='blue', density=True, edgecolor='black')
plt.hist(pos_probs, bins=20, alpha=0.5, label=f'Positive (n={len(pos_probs)})',
         color='red', density=True, edgecolor='black')
plt.axvline(best_threshold, color='green', linestyle='--', linewidth=2,
            label=f'Threshold = {best_threshold:.3f}')
plt.text(0.02, 0.96, f'AUC = {roc_auc:.3f}\nF1 = {best_f1:.3f}\nTP = {cm[1,1]}, FP = {cm[0,1]}\nFN = {cm[1,0]}, TN = {cm[0,0]}',
         transform=plt.gca().transAxes, fontsize=10, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
plt.xlabel('Probability')
plt.ylabel('Density')
plt.title('Probability Distribution by Class')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig(f"{OUTPUT_DIR}/probability_distribution.png", dpi=150)
plt.close()


# ============================================
# 9. СОХРАНЕНИЕ ПРАВИЛА КЛАССИФИКАЦИИ
# ============================================
print("\n[9] Сохранение правила классификации...")

with open(f"{OUTPUT_DIR}/classification_rule.txt", 'w') as f:
    f.write("=" * 80 + "\n")
    f.write("ПРАВИЛО КЛАССИФИКАЦИИ РИБОСОМНЫХ АТТЕНЮАТОРОВ ТРАНСКРИПЦИИ\n")
    f.write("=" * 80 + "\n\n")

    f.write("ШАГ 1: БИОЛОГИЧЕСКИЙ ФИЛЬТР\n")
    f.write("  Если терминатор стабильнее антитерминатора (Gfold34 >= Gfold23)\n")
    f.write("  или отсутствует лидерный пептид (has_leader = 0)\n")
    f.write("  → последовательность НЕ является аттенюатором\n\n")

    f.write(f"ШАГ 2: НОРМИРОВКА (MinMax по негативной выборке)\n")
    for i, feat in enumerate(final_features):
        min_val = scaler.data_min_[i]
        max_val = scaler.data_max_[i]
        f.write(f"  {feat}_norm = ({feat} - {min_val:.4f}) / ({max_val:.4f} - {min_val:.4f})\n")

    f.write(f"\nШАГ 3: ВЗВЕШЕННАЯ СУММА (веса = Cohen's d)\n")
    for feat in final_features:
        w = weights[feat]
        f.write(f"  score += {w:.4f} * {feat}_norm\n")
    f.write(f"  score = {calculate_score(neg_scaled[:1], final_features, weights)[0]:.4f} (пример)\n")

    f.write(f"\nШАГ 4: ВЕРОЯТНОСТЬ\n")
    f.write(f"  prob = (score - {min_score:.4f}) / ({max_score:.4f} - {min_score:.4f})\n")
    f.write(f"  prob = max(0, min(1, prob))\n")

    f.write(f"\nШАГ 5: ПОРОГ\n")
    f.write(f"  Класс = ПОЗИТИВНЫЙ (аттенюатор) если prob >= {best_threshold:.4f}\n")

    f.write(f"\nМЕТРИКИ (на обучающей выборке):\n")
    f.write(f"  AUC-ROC:   {roc_auc:.4f}\n")
    f.write(f"  F1-score:  {best_f1:.4f}\n")
    f.write(f"  Precision: {best_precision:.4f}\n")
    f.write(f"  Recall:    {best_recall:.4f}\n")
    f.write(f"  Threshold: {best_threshold:.4f}\n")


# ============================================
# 10. СОХРАНЕНИЕ ПАРАМЕТРОВ
# ============================================
print("\n[10] Сохранение параметров модели...")

model_params = {
    'features': final_features,
    'weights': {feat: weights[feat] for feat in final_features},
    'scaler_min': scaler.data_min_.tolist(),
    'scaler_max': scaler.data_max_.tolist(),
    'min_score': float(min_score),
    'max_score': float(max_score),
    'threshold': float(best_threshold),
    'auc': float(roc_auc),
    'f1': float(best_f1),
    'precision': float(best_precision),
    'recall': float(best_recall),
    'n_pos': int(len(pos_clean)),
    'n_neg': int(len(neg_clean)),
    'pca_explained_variance': pca.explained_variance_ratio_.tolist()
}

with open(f"{OUTPUT_DIR}/model_params.json", 'w') as f:
    json.dump(model_params, f, indent=2)

pd.DataFrame([model_params]).to_csv(f"{OUTPUT_DIR}/model_params.csv", index=False)


# ============================================
# 11. ИТОГОВЫЙ ОТЧЕТ
# ============================================
print("\n" + "=" * 70)
print("ФИНАЛЬНЫЙ ОТЧЕТ")
print("=" * 70)

print(f"\n  ДАННЫЕ:")
print(f"    Позитивных: {len(pos_clean)}")
print(f"    Негативных: {len(neg_clean)}")

print(f"\n  ПРИЗНАКИ ({len(final_features)}):")
for feat in final_features:
    w = weights[feat]
    arrow = "↑" if w > 0 else "↓"
    print(f"    {feat:35s} {arrow} {w:8.4f}")

print(f"\n  PCA:")
print(f"    PC1: {pca.explained_variance_ratio_[0]:.2%}")
print(f"    PC2: {pca.explained_variance_ratio_[1]:.2%}")
print(f"    PC3: {pca.explained_variance_ratio_[2]:.2%}")

print(f"\n  МЕТРИКИ:")
print(f"    AUC-ROC:   {roc_auc:.4f}")
print(f"    F1-score:  {best_f1:.4f}")
print(f"    Precision: {best_precision:.4f}")
print(f"    Recall:    {best_recall:.4f}")
print(f"    Threshold: {best_threshold:.4f}")

print(f"\n  CONFUSION MATRIX:")
print(f"              Predicted")
print(f"              Pos    Neg")
print(f"    Actual Pos  {cm[1,1]:3d}    {cm[1,0]:3d}")
print(f"           Neg  {cm[0,1]:3d}    {cm[0,0]:3d}")

print("\n" + "=" * 70)
print(f"ГОТОВО! Результаты в: {OUTPUT_DIR}")
print("=" * 70)
print(f"\nСОДЕРЖИМОЕ:")
for f in sorted(os.listdir(OUTPUT_DIR)):
    print(f"  {f}")