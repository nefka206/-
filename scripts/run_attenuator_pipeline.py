#!/usr/bin/env python3
"""
run_attenuator_pipeline_v2.py - Обертка для запуска integrated_pipeline + classify_attenuator_v4
"""

import subprocess
import argparse
import os
import sys

def main():
    parser = argparse.ArgumentParser(description='Полный пайплайн поиска аттенюаторов (v2 с 12 признаками)')
    parser.add_argument('input_fasta', help='Входной FASTA файл')
    parser.add_argument('-o', '--output', default='attenuator_results_v4.csv',
                       help='Выходной CSV файл с результатами')
    parser.add_argument('--p_findterm', type=int, default=0,
                       help='Режим поиска терминатора (1=неизвестный конец, 0=известный)')
    parser.add_argument('--tmpdir', default='./temp_pipeline',
                       help='Временная директория')
    parser.add_argument('--keep-temp', action='store_true',
                       help='Не удалять временные файлы')
    parser.add_argument('-v', '--verbose', action='store_true',
                       help='Подробный вывод')
    
    args = parser.parse_args()
    
    # Временный файл для признаков
    features_file = args.output.replace('.csv', '_features.csv')
    
    # Шаг 1: integrated_pipeline
    print("\n" + "="*70)
    print("ШАГ 1: ИНТЕГРИРОВАННЫЙ ПАЙПЛАЙН (поиск структур и пептидов)")
    print("="*70)
    
    cmd1 = [
        "python", "integrated_pipeline.py",
        args.input_fasta,
        "-o", features_file,
        "--p_findterm", str(args.p_findterm),
        "--tmpdir", args.tmpdir
    ]
    if args.keep_temp:
        cmd1.append("--keep-temp")
    if args.verbose:
        cmd1.append("-v")
    
    print(f"Команда: {' '.join(cmd1)}")
    result1 = subprocess.run(cmd1)
    
    if result1.returncode != 0:
        print("❌ Ошибка на шаге integrated_pipeline")
        sys.exit(1)
    
    if not os.path.exists(features_file):
        print(f"❌ Файл {features_file} не создан")
        sys.exit(1)
    
    # Шаг 2: classify_attenuator_v4
    print("\n" + "="*70)
    print("ШАГ 2: КЛАССИФИКАЦИЯ АТТЕНЮАТОРОВ (12 признаков)")
    print("="*70)
    
    cmd2 = [
        "python", "classify_attenuator.py",
        features_file,
        "-o", args.output
    ]
    if args.verbose:
        cmd2.append("-v")
    
    print(f"Команда: {' '.join(cmd2)}")
    result2 = subprocess.run(cmd2)
    
    if result2.returncode != 0:
        print("❌ Ошибка на шаге classify_attenuator_v4")
        sys.exit(1)
    
    # Удаляем временный файл с признаками
    if not args.keep_temp and os.path.exists(features_file):
        os.remove(features_file)
        print(f"\n🧹 Удален временный файл: {features_file}")
    
    print(f"\n✅ ГОТОВО! Результаты в {args.output}")

if __name__ == "__main__":
    main()