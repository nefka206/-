#!/usr/bin/env python3
"""
classify_attenuator_retrained.py - Классификатор аттенюаторов
Параметры из финального анализа (classification_rule.txt)
Структура как в v4, но с обновленными весами и нормировкой
"""

import pandas as pd
import numpy as np
import argparse
from sklearn.metrics import f1_score

# ============================================
# ПАРАМЕТРЫ (из classification_rule.txt)
# ============================================

# 16 признаков (как в обученной модели)
KEY_FEATURES = [
    # Блок 1: Лидерный пептид (сильнейшие)
    'leader_max_run',           # d = +2.5005
    'leader_score',             # d = +1.1535
    'reg_ratio',                # d = +0.9962
    'peptide_length',           # d = +0.5317
    # Блок 2: Терминатор (G34)
    'freq_MFE34',               # d = +0.6469
    'mul_prob34',               # d = +0.6587
    'mul_sl34_prob',            # d = +0.5914
    'Gfold34.G.1',              # d = +0.5266
    # Блок 3: Антитерминатор (G23)
    'G23.len',                  # d = -0.9675
    'ddG.SL',                   # d = -0.7821
    # Блок 4: Позиционные/переключение
    'peptide_start',            # d = -0.9972
    'overlap',                  # d = -0.6793
    'fcG.SL',                   # d = +1.0488
    'len_ratio',                # d = +0.5200
    # Блок 5: Контекст
    'T_after_peptide',          # d = +0.5807
    'dist_peptide_T',           # d = +0.5654
]

# Веса (Cohen's d из финального анализа)
WEIGHTS = {
    # Блок 1
    'leader_max_run': 2.5005,
    'leader_score': 1.1535,
    'reg_ratio': 0.9962,
    'peptide_length': 0.5317,
    # Блок 2
    'freq_MFE34': 0.6469,
    'mul_prob34': 0.6587,
    'mul_sl34_prob': 0.5914,
    'Gfold34.G.1': 0.5266,
    # Блок 3
    'G23.len': -0.9675,
    'ddG.SL': -0.7821,
    # Блок 4
    'peptide_start': -0.9972,
    'overlap': -0.6793,
    'fcG.SL': 1.0488,
    'len_ratio': 0.5200,
    # Блок 5
    'T_after_peptide': 0.5807,
    'dist_peptide_T': 0.5654,
}

# Границы MinMax-нормировки (из обучающей выборки, из classification_rule.txt)
NORM_PARAMS = {
    'leader_max_run': {'min': 1.0, 'max': 4.0},
    'leader_score': {'min': 10.0, 'max': 49.0},
    'reg_ratio': {'min': 0.077, 'max': 0.775},
    'peptide_length': {'min': 12.0, 'max': 50.0},
    'freq_MFE34': {'min': 0.0, 'max': 0.5595},
    'mul_prob34': {'min': 0.0, 'max': 0.3747},
    'mul_sl34_prob': {'min': 0.1231, 'max': 0.8104},
    'Gfold34.G.1': {'min': 0.0, 'max': 34.7},
    'G23.len': {'min': -0.6033, 'max': -0.0069},
    'ddG.SL': {'min': -17.5, 'max': 20.8},
    'peptide_start': {'min': 1.0, 'max': 219.0},
    'overlap': {'min': 5.0, 'max': 41.0},
    'fcG.SL': {'min': 0.0317, 'max': 13.4},
    'len_ratio': {'min': 0.5946, 'max': 3.9444},
    'T_after_peptide': {'min': 0.0, 'max': 1.0},
    'dist_peptide_T': {'min': -49.0, 'max': 215.0},
}

# Границы raw_score для маппинга в вероятность
MIN_SCORE = -0.1076
MAX_SCORE = 10.0866

# Порог классификации (оптимизирован по F1)
DEFAULT_THRESHOLD = 0.4472


# ============================================
# ФУНКЦИИ (без изменений, структура та же)
# ============================================

def normalize(value, feat):
    """Нормировка значения в диапазон [0, 1]"""
    p = NORM_PARAMS.get(feat)
    if p is None or pd.isna(value):
        return 0.5
    if p['max'] == p['min']:
        return 0.5
    norm = (value - p['min']) / (p['max'] - p['min'])
    return max(0.0, min(1.0, norm))


def calculate_score(row):
    """Расчет raw_score для одной последовательности"""
    
    # Биологический фильтр: терминатор должен быть стабильнее антитерминатора
    if pd.notna(row.get('Gfold34')) and pd.notna(row.get('Gfold23')):
        if row['Gfold34'] >= row['Gfold23']:
            return {'score': -5.0, 'passed': False, 'reason': 'TM_not_stable'}
    
    # Проверка наличия признаков
    missing = [f for f in KEY_FEATURES if pd.isna(row.get(f))]
    if missing:
        return {'score': 0.0, 'passed': True, 'reason': f'missing: {missing[:3]}'}
    
    # Взвешенная сумма
    score = 0.0
    for f in KEY_FEATURES:
        w = WEIGHTS.get(f, 0)
        n = normalize(row[f], f)
        score += w * n
    
    # Бонус за сильный лидерный пептид (как в v4)
    if pd.notna(row.get('leader_max_run')):
        if row['leader_max_run'] >= 4:
            score += 0.4
        elif row['leader_max_run'] == 3:
            score += 0.2
    
    return {'score': score, 'passed': True, 'reason': 'ok'}


def probability_from_score(raw_score):
    """Маппинг raw_score в вероятность [0, 1]"""
    if raw_score <= MIN_SCORE:
        return 0.0
    if raw_score >= MAX_SCORE:
        return 1.0
    return (raw_score - MIN_SCORE) / (MAX_SCORE - MIN_SCORE)


def find_optimal_threshold(df, label_col='true_label', prob_col='probability'):
    """Находит оптимальный порог по F1-score"""
    if label_col not in df.columns or prob_col not in df.columns:
        return DEFAULT_THRESHOLD
    
    y_true = df[label_col].values
    y_prob = df[prob_col].values
    
    best_f1 = 0
    best_threshold = DEFAULT_THRESHOLD
    
    for t in np.arange(0.1, 0.95, 0.01):
        y_pred = (y_prob >= t).astype(int)
        if len(np.unique(y_pred)) > 1:
            f1 = f1_score(y_true, y_pred, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = t
    
    return best_threshold


def classify_all(df, threshold=None, verbose=False):
    """Классификация всех записей"""
    results = []
    
    for _, row in df.iterrows():
        res = calculate_score(row)
        raw_score = res['score']
        prob = probability_from_score(raw_score)
        
        results.append({
            'ID': row.get('ID', ''),
            'probability': round(prob, 4),
            'raw_score': round(raw_score, 3),
            'biofilter_passed': res['passed'],
            'biofilter_reason': res['reason'],
            'predicted_class': None
        })
    
    results_df = pd.DataFrame(results)
    
    # Определяем порог
    if threshold is None:
        threshold = DEFAULT_THRESHOLD
        if verbose and 'true_label' in df.columns:
            results_df['true_label'] = df['true_label'].values
            opt_thresh = find_optimal_threshold(results_df)
            if opt_thresh != DEFAULT_THRESHOLD:
                print(f"   📊 Оптимальный порог по F1: {opt_thresh:.4f}")
                threshold = opt_thresh
    
    # Применяем порог
    results_df['predicted_class'] = (results_df['probability'] >= threshold).astype(int)
    if 'true_label' in results_df.columns:
        results_df = results_df.drop(columns=['true_label'])
    
    return results_df, threshold


def print_report(preds, threshold, n_total):
    """Вывод отчета"""
    n_pos = preds['predicted_class'].sum()
    n_pass = preds['biofilter_passed'].sum()
    
    print(f"\n{'='*60}")
    print("📊 КЛАССИФИКАТОР АТТЕНЮАТОРОВ (обученная модель)")
    print(f"{'='*60}")
    print(f"\n   Всего записей: {n_total}")
    print(f"   Прошли биофильтр: {n_pass}/{n_total}")
    print(f"   Кандидатов: {n_pos}/{n_total} ({n_pos/max(1,n_total)*100:.1f}%)")
    print(f"   Порог: {threshold:.4f}")
    
    # Ожидаемые метрики с обучающей выборки
    print(f"\n   ОЖИДАЕМЫЕ МЕТРИКИ (по обучающей выборке):")
    print(f"      AUC-ROC:   0.9887")
    print(f"      F1-score:  0.8500")
    print(f"      Precision: 0.8947")
    print(f"      Recall:    0.8095")
    print(f"      Threshold: 0.4472")


def main():
    parser = argparse.ArgumentParser(
        description='Классификатор аттенюаторов (обученная модель)',
        epilog='Параметры из classification_rule.txt'
    )
    parser.add_argument('input_file', help='Входной CSV файл с признаками')
    parser.add_argument('-o', '--output', default='attenuator_predictions.csv',
                        help='Выходной CSV файл')
    parser.add_argument('-t', '--threshold', type=float, default=None,
                        help=f'Порог классификации (по умолчанию: {DEFAULT_THRESHOLD})')
    parser.add_argument('-v', '--verbose', action='store_true',
                        help='Подробный вывод')
    
    args = parser.parse_args()
    
    print(f"\n📂 Загрузка: {args.input_file}")
    df = pd.read_csv(args.input_file)
    print(f"   Записей: {len(df)}")
    
    # Проверка наличия признаков
    missing = [f for f in KEY_FEATURES if f not in df.columns]
    if missing:
        print(f"⚠️ Отсутствуют признаки: {missing}")
        print(f"   Доступны: {list(df.columns)[:15]}...")
        
        # Fallback для reg_ratio
        if 'reg_ratio' in missing and 'max_ratio' in df.columns:
            print(f"   🔧 Использую max_ratio вместо reg_ratio")
            df['reg_ratio'] = df['max_ratio']
            missing.remove('reg_ratio')
        
        if missing:
            return
    
    # Классификация
    threshold = args.threshold if args.threshold is not None else DEFAULT_THRESHOLD
    preds, used_threshold = classify_all(df, threshold, args.verbose)
    
    # Мердж с исходными данными
    out = df.copy()
    for c in ['probability', 'raw_score', 'biofilter_passed', 'biofilter_reason', 'predicted_class']:
        if c in preds.columns:
            out[c] = preds[c].values
    
    out.to_csv(args.output, index=False)
    
    # Отчет
    print_report(preds, used_threshold, len(df))
    
    if args.verbose and preds['predicted_class'].sum() > 0:
        print(f"\n🔴 КАНДИДАТЫ (топ-15):")
        candidates = preds[preds['predicted_class'] == 1].head(15)
        for _, r in candidates.iterrows():
            print(f"   • {r['ID'][:50]}: P={r['probability']:.4f} | Score={r['raw_score']:.3f}")
    
    print(f"\n💾 Сохранено: {args.output}")


if __name__ == "__main__":
    main()