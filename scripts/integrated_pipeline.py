#!/usr/bin/env python3
"""
integrated_pipeline.py - Исправленная версия для leader_peptide_finder v2
Рассчитывает расстояния между стоп-кодоном пептида и терминатором/антитерминатором
"""

import os
import sys
import subprocess
import pandas as pd
import numpy as np
import argparse
import shutil
from Bio import SeqIO

class IntegratedPipeline:
    def __init__(self, tmpdir="./temp_pipeline", verbose=False):
        self.tmpdir = os.path.abspath(tmpdir)
        self.verbose = verbose
        os.makedirs(self.tmpdir, exist_ok=True)
        
    def run_pasific(self, fasta_file, p_findterm=0):
        """Запускает PASIFIC экстрактор"""
        if self.verbose:
            print(f"\n🔬 Запуск PASIFIC экстрактора...")
        
        temp_fasta = os.path.join(self.tmpdir, "input.fasta")
        shutil.copy2(fasta_file, temp_fasta)
        
        output_file = os.path.join(self.tmpdir, "pasific_output.csv")
        
        cmd = [
            "python", "pasific_extractor.py",
            temp_fasta,
            "-o", output_file,
            "-v",
            "--p_findterm", str(p_findterm)
        ]
        
        if self.verbose:
            print(f"   Команда: {' '.join(cmd)}")
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode != 0:
            print(f"   ❌ Ошибка PASIFIC")
            if self.verbose and result.stderr:
                print(f"   STDERR: {result.stderr[:500]}")
            return None
        
        if not os.path.exists(output_file):
            print(f"   ❌ Выходной файл не создан")
            return None
        
        df = pd.read_csv(output_file)
        print(f"   ✅ Получено {len(df)} записей")
        return df
    
    def run_leader_finder(self, fasta_file):
        """Запускает поиск лидерных пептидов (новая версия leader_peptide_finder.py)"""
        if self.verbose:
            print(f"\n🧬 Запуск поиска лидерных пептидов...")
        
        temp_fasta = os.path.join(self.tmpdir, "input.fasta")
        if not os.path.exists(temp_fasta):
            shutil.copy2(fasta_file, temp_fasta)
        
        output_file = os.path.join(self.tmpdir, "leader_output.csv")
        
        cmd = [
            "python", "leader_peptide_finder.py",
            temp_fasta,
            "-o", output_file,
            "-v"
        ]
        
        if self.verbose:
            print(f"   Команда: {' '.join(cmd)}")
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode != 0:
            print(f"   ❌ Ошибка leader_finder")
            if self.verbose and result.stderr:
                print(f"   STDERR: {result.stderr[:500]}")
            return None
        
        if not os.path.exists(output_file):
            print(f"   ❌ Выходной файл не создан")
            return None
        
        df = pd.read_csv(output_file)
        found = df['has_leader'].sum() if 'has_leader' in df.columns else 0
        print(f"   ✅ Найдено лидерных пептидов: {found}/{len(df)}")
        return df
    
    def calculate_overlap_and_distances(self, pasific_df, leader_df):
        """
        Расчет перекрытия и расстояний между пептидом и структурами
        """
        if self.verbose:
            print(f"\n📐 Расчет перекрытий и расстояний...")
        
        # Нормализуем ID
        pasific_df['merge_id'] = pasific_df['ID'].astype(str).apply(
            lambda x: x.split('|')[0] if '|' in x else x
        )
        
        if 'ID' in leader_df.columns:
            leader_df['merge_id'] = leader_df['ID'].astype(str).apply(
                lambda x: x.split('|')[0] if '|' in x else x
            )
        else:
            leader_df['merge_id'] = leader_df.index.astype(str)
        
        # Словарь лидерных пептидов (НОВЫЕ имена колонок)
        leader_dict = {}
        for _, row in leader_df.iterrows():
            if row.get('has_leader', 0) == 1:
                try:
                    # НОВЫЕ имена колонок из leader_peptide_finder.py
                    start = int(row.get('peptide_start')) if pd.notna(row.get('peptide_start')) else None
                    end = int(row.get('peptide_end')) if pd.notna(row.get('peptide_end')) else None
                    
                    if start and end:
                        leader_dict[row['merge_id']] = {
                            'peptide_start': start,
                            'peptide_end': end,          # ПОЗИЦИЯ СТОП-КОДОНА
                            'peptide_seq': row.get('peptide_seq'),
                            'peptide_full': row.get('peptide_full'),
                            'peptide_length': row.get('peptide_length'),
                            'leader_score': float(row.get('leader_score', 0)) if pd.notna(row.get('leader_score')) else 0,
                            'leader_max_run': row.get('leader_max_run'),
                            'reg_ratio': row.get('reg_ratio'),
                            'start_codon': row.get('start_codon'),
                            'stop_codon': row.get('stop_codon')
                        }
                except (ValueError, TypeError) as e:
                    if self.verbose:
                        print(f"   ⚠️ Ошибка парсинга для {row['merge_id']}: {e}")
                    continue
        
        if self.verbose:
            print(f"   Найдено лидерных пептидов в словаре: {len(leader_dict)}")
        
        # Добавляем информацию в результат
        result_df = pasific_df.copy()
        
        # Базовые поля
        result_df['has_leader'] = 0
        result_df['peptide_start'] = None
        result_df['peptide_end'] = None
        result_df['peptide_seq'] = None
        result_df['peptide_full'] = None
        result_df['peptide_length'] = None
        result_df['leader_score'] = 0
        result_df['leader_max_run'] = 0
        result_df['reg_ratio'] = 0
        result_df['start_codon'] = None
        result_df['stop_codon'] = None
        
        # Дополнительные поля для расстояний
        result_df['overlap_peptide_T'] = 0        # Перекрытие пептида с терминатором
        result_df['dist_peptide_T'] = None        # Расстояние от стоп-кодона до терминатора
        result_df['dist_peptide_AT'] = None       # Расстояние от стоп-кодона до антитерминатора
        
        stats = {'total': 0, 'with_peptide': 0}
        
        for idx, row in result_df.iterrows():
            merge_id = row['merge_id']
            
            if merge_id in leader_dict:
                ld = leader_dict[merge_id]
                stats['total'] += 1
                stats['with_peptide'] += 1
                
                # Заполняем данные лидера
                result_df.at[idx, 'has_leader'] = 1
                result_df.at[idx, 'peptide_start'] = ld['peptide_start']
                result_df.at[idx, 'peptide_end'] = ld['peptide_end']
                result_df.at[idx, 'peptide_seq'] = ld['peptide_seq']
                result_df.at[idx, 'peptide_full'] = ld.get('peptide_full')
                result_df.at[idx, 'peptide_length'] = ld['peptide_length']
                result_df.at[idx, 'leader_score'] = ld['leader_score']
                result_df.at[idx, 'leader_max_run'] = ld.get('leader_max_run', 0)
                result_df.at[idx, 'reg_ratio'] = ld.get('reg_ratio', 0)
                result_df.at[idx, 'start_codon'] = ld.get('start_codon')
                result_df.at[idx, 'stop_codon'] = ld.get('stop_codon')
                
                # Получаем позиции структур из PASIFIC (1-based, как в PASIFIC)
                try:
                    T_start = int(row.get('start34')) if pd.notna(row.get('start34')) else None
                    T_end = int(row.get('end34')) if pd.notna(row.get('end34')) else None
                    
                    AT_start = int(row.get('start23')) if pd.notna(row.get('start23')) else None
                    AT_end = int(row.get('end23')) if pd.notna(row.get('end23')) else None
                except (ValueError, TypeError):
                    T_start = T_end = AT_start = AT_end = None
                
                # 1. Перекрытие пептида с терминатором
                if T_start is not None and T_end is not None:
                    overlap_start = max(ld['peptide_start'], T_start)
                    overlap_end = min(ld['peptide_end'], T_end)
                    overlap = max(0, overlap_end - overlap_start + 1)
                    result_df.at[idx, 'overlap_peptide_T'] = overlap
                
                # 2. Расстояние от стоп-кодона ПЕПТИДА до терминатора
                # Стоп-кодон находится на позиции peptide_end
                # Расстояние = позиция_начала_Т - позиция_стоп_кодона (если Т начинается после стопа)
                if T_start is not None and ld['peptide_end'] is not None:
                    dist = T_start - ld['peptide_end']
                    result_df.at[idx, 'dist_peptide_T'] = dist
                    if self.verbose and stats['total'] <= 5:
                        print(f"\n   📍 {merge_id}: dist_peptide_T = {dist} nt (T_start={T_start}, peptide_end={ld['peptide_end']})")
                
                # 3. Расстояние от стоп-кодона ПЕПТИДА до антитерминатора
                if AT_start is not None and ld['peptide_end'] is not None:
                    dist = AT_start - ld['peptide_end']
                    result_df.at[idx, 'dist_peptide_AT'] = dist
                    if self.verbose and stats['total'] <= 5:
                        print(f"      dist_peptide_AT = {dist} nt (AT_start={AT_start}, peptide_end={ld['peptide_end']})")
                
                # Вычисляем положительность дистанций для отладки
                if self.verbose and stats['total'] <= 5:
                    print(f"      Терминатор: {T_start}-{T_end}")
                    print(f"      Антитерминатор: {AT_start}-{AT_end}")
        
        # Удаляем временную колонку
        result_df = result_df.drop(columns=['merge_id'])
        
        if self.verbose:
            print(f"\n   📊 Статистика:")
            print(f"      Всего записей: {len(result_df)}")
            print(f"      С лидерными пептидами: {stats['with_peptide']}")
            
            # Статистика по расстояниям
            distances_T = result_df[result_df['dist_peptide_T'].notna()]['dist_peptide_T']
            distances_AT = result_df[result_df['dist_peptide_AT'].notna()]['dist_peptide_AT']
            
            if len(distances_T) > 0:
                print(f"      dist_peptide_T: min={distances_T.min():.0f}, max={distances_T.max():.0f}, median={distances_T.median():.0f}")
            if len(distances_AT) > 0:
                print(f"      dist_peptide_AT: min={distances_AT.min():.0f}, max={distances_AT.max():.0f}, median={distances_AT.median():.0f}")
        
        return result_df
    
    def add_derived_features(self, df):
        """Добавляет производные признаки"""
        if self.verbose:
            print(f"\n📊 Добавление производных признаков...")
        
        # Энергетические соотношения
        if 'Gfold23' in df.columns and 'Gfold34' in df.columns:
            df['ddG'] = df['Gfold23'] - df['Gfold34']
            df['fcG'] = df['Gfold23'] / df['Gfold34'].replace(0, np.nan)
        
        if 'G23' in df.columns and 'G34' in df.columns:
            df['ddG.SL'] = df['G23'] - df['G34']
            df['fcG.SL'] = df['G23'] / df['G34'].replace(0, np.nan)
        
        # Отношение длин
        if 'len23' in df.columns and 'len34' in df.columns:
            df['len_ratio'] = df['len23'] / df['len34'].replace(0, np.nan)
        
        # Флаг перекрытия пептида с терминатором
        df['has_overlap'] = (df['overlap_peptide_T'] > 0).astype(int)
        
        # Флаг: терминатор после пептида (dist положительный)
        df['T_after_peptide'] = (df['dist_peptide_T'] > 0).astype(int)
        
        # Флаг: антитерминатор после пептида
        df['AT_after_peptide'] = (df['dist_peptide_AT'] > 0).astype(int)
        
        if self.verbose:
            print(f"   ✅ Добавлены производные признаки")
        
        return df
    
    def run(self, fasta_file, output_file, p_findterm=0, keep_temp=False):
        """Запускает пайплайн"""
        print("\n" + "="*70)
        print("🚀 ИНТЕГРИРОВАННЫЙ ПАЙПЛАЙН")
        print("="*70)
        print(f"Входной файл: {fasta_file}")
        print(f"Выходной файл: {output_file}")
        print(f"p_findterm: {p_findterm}")
        
        # Шаг 1: PASIFIC
        pasific_df = self.run_pasific(fasta_file, p_findterm)
        if pasific_df is None:
            print("❌ Ошибка PASIFIC")
            return None
        
        # Шаг 2: Лидерные пептиды
        leader_df = self.run_leader_finder(fasta_file)
        if leader_df is None:
            print("⚠️ Поиск лидерных пептидов не удался")
            leader_df = pd.DataFrame({'ID': pasific_df['ID'], 'has_leader': 0})
        
        # Шаг 3: Расчет перекрытия и расстояний
        merged_df = self.calculate_overlap_and_distances(pasific_df, leader_df)
        
        # Шаг 4: Добавление признаков
        final_df = self.add_derived_features(merged_df)
        
        # Шаг 5: Сохранение
        final_df.to_csv(output_file, index=False)
        
        print(f"\n✅ Готово! {len(final_df)} записей в {output_file}")
        
        # Статистика
        if 'has_leader' in final_df.columns:
            with_leader = final_df['has_leader'].sum()
            print(f"📊 С лидерами: {with_leader}/{len(final_df)} ({with_leader/len(final_df)*100:.1f}%)")
        
        if 'dist_peptide_T' in final_df.columns:
            valid_dists = final_df[final_df['dist_peptide_T'].notna()]['dist_peptide_T']
            if len(valid_dists) > 0:
                print(f"📏 dist_peptide_T: медиана={valid_dists.median():.0f} nt, среднее={valid_dists.mean():.0f} nt")
        
        if 'dist_peptide_AT' in final_df.columns:
            valid_dists = final_df[final_df['dist_peptide_AT'].notna()]['dist_peptide_AT']
            if len(valid_dists) > 0:
                print(f"📏 dist_peptide_AT: медиана={valid_dists.median():.0f} nt, среднее={valid_dists.mean():.0f} nt")
        
        # Очистка
        if not keep_temp:
            shutil.rmtree(self.tmpdir, ignore_errors=True)
            print(f"🧹 Временные файлы удалены")
        
        return final_df

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input_fasta', help='Входной FASTA файл')
    parser.add_argument('-o', '--output', default='integrated_results.csv')
    parser.add_argument('--p_findterm', type=int, default=0)
    parser.add_argument('--tmpdir', default='./temp_pipeline')
    parser.add_argument('--keep-temp', action='store_true')
    parser.add_argument('-v', '--verbose', action='store_true')
    
    args = parser.parse_args()
    
    pipeline = IntegratedPipeline(tmpdir=args.tmpdir, verbose=args.verbose)
    pipeline.run(
        fasta_file=args.input_fasta,
        output_file=args.output,
        p_findterm=args.p_findterm,
        keep_temp=args.keep_temp
    )

if __name__ == "__main__":
    main()