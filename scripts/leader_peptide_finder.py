#!/usr/bin/env python3
"""
leader_peptide_finder.py - Поиск лидерных пептидов для рибосомных аттенюаторов
Работает из командной строки: python leader_peptide_finder.py input.fasta -o output.csv
ИСПРАВЛЕННАЯ ВЕРСИЯ: обрабатывает случаи, когда ORF найден, но best_orf остаётся None
"""

import pandas as pd
from Bio import SeqIO
from Bio.Seq import Seq
from collections import Counter
import argparse

# ========== КОНФИГУРАЦИЯ ==========
MIN_PEPTIDE_LENGTH = 12
MAX_PEPTIDE_LENGTH = 55
MAX_SEARCH_LENGTH = 300

# Регуляторные аминокислоты
REGULATORY_AA = {'I', 'V', 'L', 'T', 'H', 'F', 'W', 'P'}

START_CODONS = {'ATG': 10, 'GTG': 3}
STOP_CODONS = ['TAA', 'TAG', 'TGA']

# ========== ФУНКЦИИ ==========

def find_orfs_in_leader(sequence):
    """Ищет ORF в первых MAX_SEARCH_LENGTH нуклеотидах."""
    sequence = sequence.upper().replace('U', 'T')
    search_region = sequence[:MAX_SEARCH_LENGTH]
    seq_len = len(search_region)
    orfs = []
    
    frame = 0
    while frame < 3:
        i = frame
        while i < seq_len - 2:
            codon = search_region[i:i+3]
            if codon in START_CODONS:
                for j in range(i + 3, seq_len - 2, 3):
                    stop_codon = search_region[j:j+3]
                    if stop_codon in STOP_CODONS:
                        orf_seq = search_region[i:j+3]
                        orf_length = (j - i) // 3 + 1
                        
                        if MIN_PEPTIDE_LENGTH <= orf_length <= MAX_PEPTIDE_LENGTH:
                            try:
                                peptide = str(Seq(orf_seq).translate())
                                if '*' in peptide[:-1]:
                                    break
                                peptide = peptide[:-1]
                                
                                orfs.append({
                                    'start': i + 1,
                                    'end': j + 3,
                                    'length_nt': j + 3 - i,
                                    'length_aa': orf_length,
                                    'sequence': orf_seq,
                                    'peptide': peptide,
                                    'start_codon': codon,
                                    'stop_codon': stop_codon
                                })
                            except:
                                pass
                        break
            i += 1
        frame += 1
    return orfs

def score_peptide(orf):
    """
    Возвращает (score, max_run_length, reg_ratio)
    max_run_length = максимальное количество ЛЮБЫХ аминокислот подряд
    """
    peptide = orf['peptide']
    length = len(peptide)
    score = 0
    
    # 1. Старт-кодон
    score += START_CODONS.get(orf['start_codon'], 0)
    
    # 2. Длина
    if 14 <= length <= 25:
        score += 4
    elif 12 <= length <= 35:
        score += 2
    elif 35 < length <= 55:
        score += 2
    
    # 3. Доля регуляторных аминокислот
    reg_count = sum(1 for aa in peptide if aa in REGULATORY_AA)
    reg_ratio = reg_count / length if length > 0 else 0
    
    if reg_ratio >= 0.35:
        score += 15
    elif reg_ratio >= 0.25:
        score += 10
    elif reg_ratio >= 0.15:
        score += 5
    
    # 4. Тандемные повторы регуляторных аминокислот
    max_tandem = 0
    current_tandem = 0
    for aa in peptide:
        if aa in REGULATORY_AA:
            current_tandem += 1
            max_tandem = max(max_tandem, current_tandem)
        else:
            current_tandem = 0
    
    if max_tandem >= 4:
        score += 20
    elif max_tandem == 3:
        score += 12
    elif max_tandem == 2:
        score += 6
    
    # 5. max_run_length (ЛЮБЫЕ повторы, не только регуляторные)
    max_run_length = 1
    current_run = 1
    for i in range(1, len(peptide)):
        if peptide[i] == peptide[i-1]:
            current_run += 1
            max_run_length = max(max_run_length, current_run)
        else:
            current_run = 1
    
    # 6. Штраф за доминирование НЕрегуляторной аминокислоты
    counts = Counter(peptide)
    if counts:
        max_aa, max_count = max(counts.items(), key=lambda x: x[1])
        max_ratio = max_count / length if length > 0 else 0
        
        if max_aa not in REGULATORY_AA:
            if max_ratio >= 0.4:
                score -= 20
            elif max_ratio >= 0.3:
                score -= 5
    
    # 7. Штраф за гомополимеры НЕрегуляторных аминокислот
    max_homo = 1
    current_homo = 1
    homo_aa = None
    prev = None
    for aa in peptide:
        if aa == prev:
            current_homo += 1
            if current_homo > max_homo:
                max_homo = current_homo
                homo_aa = aa
        else:
            current_homo = 1
            prev = aa
    
    if max_homo >= 4 and homo_aa not in REGULATORY_AA:
        score -= 15
    elif max_homo == 3 and homo_aa not in REGULATORY_AA:
        score -= 5
    
    return score, max_run_length, reg_ratio

def process_fasta(input_fasta, output_csv, verbose=False):
    """Обрабатывает FASTA файл"""
    if verbose:
        print("\n" + "="*70)
        print("🔍 ПОИСК ЛИДЕРНЫХ ПЕПТИДОВ В АТТЕНЮАТОРАХ")
        print("="*70)
    
    results = []
    
    for record in SeqIO.parse(input_fasta, "fasta"):
        seq_id = record.id
        sequence = str(record.seq).upper().replace('\n', '').replace(' ', '')
        
        orfs = find_orfs_in_leader(sequence)
        
        if orfs:
            best_orf = None
            best_score = -1
            best_max_run = 0
            best_reg_ratio = 0
            
            for orf in orfs:
                try:
                    score, max_run, reg_ratio = score_peptide(orf)
                    if score > best_score:
                        best_score = score
                        best_orf = orf
                        best_max_run = max_run
                        best_reg_ratio = reg_ratio
                except Exception as e:
                    # Если какой-то ORF вызвал ошибку, пропускаем его
                    if verbose:
                        print(f"  ⚠️ Ошибка при скорении ORF для {seq_id}: {e}")
                    continue
            
            # ========== ИСПРАВЛЕНИЕ: проверяем, найден ли best_orf ==========
            if best_orf is not None:
                result = {
                    'ID': seq_id,
                    'has_leader': 1,
                    'leader_score': best_score,
                    'leader_max_run': best_max_run,
                    'reg_ratio': round(best_reg_ratio, 3),
                    'peptide_start': best_orf['start'],
                    'peptide_end': best_orf['end'],
                    'peptide_length': best_orf['length_aa'],
                    'peptide_seq': best_orf['peptide'][:50],
                    'peptide_full': best_orf['peptide'],
                    'start_codon': best_orf['start_codon'],
                    'stop_codon': best_orf['stop_codon'],
                }
            else:
                # ORF найдены, но ни один не прошел скоринг (маловероятно, но на всякий случай)
                result = {
                    'ID': seq_id,
                    'has_leader': 0,
                    'leader_score': 0,
                    'leader_max_run': 0,
                    'reg_ratio': 0,
                    'peptide_start': None,
                    'peptide_end': None,
                    'peptide_length': None,
                    'peptide_seq': None,
                    'peptide_full': None,
                    'start_codon': None,
                    'stop_codon': None,
                }
        else:
            # ORF не найдены
            result = {
                'ID': seq_id,
                'has_leader': 0,
                'leader_score': 0,
                'leader_max_run': 0,
                'reg_ratio': 0,
                'peptide_start': None,
                'peptide_end': None,
                'peptide_length': None,
                'peptide_seq': None,
                'peptide_full': None,
                'start_codon': None,
                'stop_codon': None,
            }
        
        results.append(result)
    
    df = pd.DataFrame(results)
    df.to_csv(output_csv, index=False)
    
    if verbose:
        print(f"\n✅ Сохранено {len(df)} записей в {output_csv}")
        print(f"📊 Найдено лидерных пептидов: {df['has_leader'].sum()}/{len(df)}")
        
        if df['has_leader'].sum() > 0:
            leaders = df[df['has_leader'] == 1]
            print(f"\n📈 Статистика по найденным пептидам:")
            print(f"   Средний скор: {leaders['leader_score'].mean():.1f}")
            print(f"   Средний leader_max_run: {leaders['leader_max_run'].mean():.1f}")
            print(f"   Средняя длина: {leaders['peptide_length'].mean():.1f} а.к.")
    
    return df

def main():
    parser = argparse.ArgumentParser(description='Поиск лидерных пептидов в аттенюаторах')
    parser.add_argument('input_fasta', help='Входной FASTA файл')
    parser.add_argument('-o', '--output', default='leader_peptides.csv', help='Выходной CSV файл')
    parser.add_argument('-v', '--verbose', action='store_true', help='Подробный вывод')
    
    args = parser.parse_args()
    
    process_fasta(args.input_fasta, args.output, args.verbose)

if __name__ == "__main__":
    main()