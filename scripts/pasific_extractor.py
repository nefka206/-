#!/usr/bin/env python3
"""
PASIFIC экстрактор на Python - ДИАГНОСТИЧЕСКАЯ ВЕРСИЯ
"""
import os
import re
import subprocess
import pandas as pd
import glob
import time
from Bio import SeqIO


def find_executable(name):
    """Find executable in PATH."""
    for path in os.environ["PATH"].split(os.pathsep):
        exe = os.path.join(path, name)
        if os.path.isfile(exe) and os.access(exe, os.X_OK):
            return exe
    return None


class PASIFICExtractor:
    """PASIFIC экстрактор - точная копия Perl версии"""
    
    def __init__(self, tmpdir="./", name="temp", p_P1=1, p_simpAT=1, p_limitAT=1, p_findterm=0, verbose=False, cleanup=True):
        # Добавляем / в конце если нет
        if not tmpdir.endswith('/'):
            tmpdir = tmpdir + '/'
        
        self.tmpdir = tmpdir
        self.name = name
        self.p_P1 = p_P1
        self.p_simpAT = p_simpAT
        self.p_limitAT = p_limitAT
        self.p_findterm = p_findterm
        self.verbose = verbose
        self.cleanup = cleanup
        self.original_dir = os.getcwd()
        
        self.rnalfold = find_executable('RNALfold')
        self.rnafold = find_executable('RNAfold')
        
        if not self.rnalfold or not self.rnafold:
            raise RuntimeError("ViennaRNA executables not found")
        
        if self.verbose:
            print(f"RNALfold: {self.rnalfold}")
            print(f"RNAfold: {self.rnafold}")
        
        self.TMminenergy = []
        self.ATminenergy = []
        self.stem3_len = 0
        self.loop34_len = 0
        self.stem4_len = 0
        self.allavg = 0
        self.SLavg = 0
        self.allmul = 1
        self.SLmul = 1
        self.ID = ""
        self.seq = ""
        self.seq_len = 0
        self.fold_type = ""
        self.current_ps_files = []  # PS файлы для текущей последовательности
        
        os.makedirs(self.tmpdir, exist_ok=True)
        self.out_file = self.tmpdir + f"{name}.out"
        self.out_fh = open(self.out_file, 'w')
        
        # Переходим в tmpdir для работы
        os.chdir(self.tmpdir)
        if self.verbose:
            print(f"Working directory: {os.getcwd()}")
            if self.cleanup:
                print(f"Cleanup mode: ON - PS файлы будут удаляться после каждой последовательности")
    
    def close(self):
        if hasattr(self, 'out_fh'):
            self.out_fh.close()
        os.chdir(self.original_dir)
    
    def cleanup_current_ps_files(self):
        """Удаляет PS файлы текущей последовательности"""
        if not self.cleanup or not self.current_ps_files:
            return
        
        if self.verbose:
            print(f"\n🧹 Очистка PS файлов для {self.ID}...")
        
        files_removed = 0
        for f in self.current_ps_files:
            try:
                if os.path.exists(f):
                    os.remove(f)
                    files_removed += 1
                    if self.verbose and files_removed <= 3:
                        print(f"    Удален: {os.path.basename(f)}")
            except OSError as e:
                if self.verbose:
                    print(f"    Ошибка удаления {f}: {e}")
        
        if self.verbose and files_removed > 3:
            print(f"    ... и еще {files_removed - 3} файлов")
        
        # Очищаем список
        self.current_ps_files = []
    
    def register_ps_file(self, filepath):
        """Регистрирует PS файл для текущей последовательности"""
        if filepath and os.path.exists(filepath) and filepath not in self.current_ps_files:
            self.current_ps_files.append(filepath)
    
    def run_rnalfold(self, sequence, L=45):
        """Запуск RNALfold"""
        cmd = [self.rnalfold, '-L', str(L), '-d2', '--noLP']
        try:
            result = subprocess.run(cmd, input=sequence, capture_output=True, text=True, cwd=self.tmpdir)
            return result.stdout.split('\n')
        except Exception as e:
            if self.verbose:
                print(f"RNALfold error: {e}")
            return []
    
    def run_rnafold(self, sequence, constraint=None):
        """
        Запуск RNAfold без --prefix (для версии 2.4.17)
        RNAfold создаст файлы {id}_ss.ps и {id}_dp.ps в текущей директории
        """
        # ID для файлов
        file_id = f"{self.fold_type}_{self.name}_{self.ID}"
        
        cmd = [self.rnafold, '-p', '-d2', '--noLP']
        
        if constraint:
            # Проверяем длину constraint
            if len(constraint) != len(sequence):
                if self.verbose:
                    print(f"  Warning: constraint length ({len(constraint)}) != sequence length ({len(sequence)})")
                # Подгоняем длину constraint
                if len(constraint) < len(sequence):
                    constraint = constraint + '.' * (len(sequence) - len(constraint))
                else:
                    constraint = constraint[:len(sequence)]
            
            cmd.extend(['-C'])
            input_data = f">{file_id}\n{sequence}\n{constraint}"
        else:
            input_data = f">{file_id}\n{sequence}"
        
        if self.verbose:
            print(f"  Running RNAfold in {self.tmpdir}")
            print(f"  CMD: {' '.join(cmd)}")
        
        try:
            # Запускаем RNAfold
            result = subprocess.run(cmd, input=input_data, capture_output=True, text=True, cwd=self.tmpdir)
            
            if self.verbose and result.stderr:
                print(f"  RNAfold stderr: {result.stderr}")
            
            # Ждем немного, чтобы файлы точно создались
            time.sleep(0.2)
            
            # RNAfold создаст файлы с ID из fasta заголовка
            expected_ss = os.path.join(self.tmpdir, f"{file_id}_ss.ps")
            expected_dp = os.path.join(self.tmpdir, f"{file_id}_dp.ps")
            
            # Регистрируем созданные PS файлы для текущей последовательности
            self.register_ps_file(expected_ss)
            self.register_ps_file(expected_dp)
            
            if self.verbose:
                print(f"  Expected SS: {os.path.basename(expected_ss)} exists: {os.path.exists(expected_ss)}")
                print(f"  Expected DP: {os.path.basename(expected_dp)} exists: {os.path.exists(expected_dp)}")
            
            return result.stdout.split('\n')
        except Exception as e:
            if self.verbose:
                print(f"RNAfold error: {e}")
            return []
    
    def find_term(self, noUseq):
        """Поиск терминатора когда известен TTS (как в Perl)"""
        helices = self.run_rnalfold(noUseq, 45)
        results = []
        
        for line in helices:
            if not line.strip() or '(' not in line:
                continue
            
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            
            structure = parts[0]
            
            # Только простые стебли
            if re.search(r'\).*\(', structure):
                continue
            
            if len(parts) == 3:
                energy_match = re.search(r'(-?\d+\.\d+)', parts[1])
                if not energy_match:
                    continue
                energy = float(energy_match.group(1))
                start = int(parts[2])
            else:
                energy_match = re.search(r'(-?\d+\.\d+)', parts[2])
                if not energy_match:
                    continue
                energy = float(energy_match.group(1))
                start = int(parts[3])
            
            length = len(structure)
            end = start + length - 1
            
            if end >= len(noUseq) - 3:
                if length >= 15:
                    results.append([structure, energy, start, length, end])
        
        if results:
            results.sort(key=lambda x: x[1])
            return results[0]
        return None
    
    def find_term_noseq(self, tseq):
        """Поиск терминатора когда TTS неизвестен (как в Perl)"""
        helices = self.run_rnalfold(tseq, 45)
        results = []
        
        for line in helices:
            if not line.strip() or '(' not in line:
                continue
            
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            
            structure = parts[0]
            
            if re.search(r'\).*\(', structure):
                continue
            
            if len(parts) == 3:
                energy_match = re.search(r'(-?\d+\.\d+)', parts[1])
                if not energy_match:
                    continue
                energy = float(energy_match.group(1))
                start = int(parts[2])
            else:
                energy_match = re.search(r'(-?\d+\.\d+)', parts[2])
                if not energy_match:
                    continue
                energy = float(energy_match.group(1))
                start = int(parts[3])
            
            if start < 25:
                continue
            
            length = len(structure)
            if length < 15:
                continue
            
            end = start + length - 1
            
            if end > len(tseq) - 9:
                continue
            
            # Длина петли
            loop_match = re.search(r'\((\.+)\)', structure)
            if not loop_match:
                continue
            loop_len = len(loop_match.group(1))
            if loop_len < 3 or loop_len > 15:
                continue
            
            # PolyU проверка
            polyU = tseq[end-1:end+10]
            if len(polyU) < 11:
                continue
            
            proximal = polyU[2:7]
            distal = polyU[7:11]
            
            u_count_prox = proximal.count('U')
            if u_count_prox < 3:
                continue
            
            if distal == 'CCCC' or all(c in 'AG' for c in distal):
                continue
            
            total_u = polyU.count('U')
            if total_u < 4:
                continue
            
            results.append([structure, energy, start, length, end])
        
        if results:
            results.sort(key=lambda x: x[1])
            chosen = results[0]
            self.seq = self.seq[:chosen[4] + 11]
            return chosen
        return None
    
    def find_antiterminator(self, no4seq):
        """Поиск антитерминатора (как в Perl)"""
        sizelim = 55 + 2 * self.stem3_len if self.p_limitAT else 1000
        simp_pattern = r'\).*\(' if self.p_simpAT else None
        
        helices = self.run_rnalfold(no4seq, sizelim)
        results = []
        
        for line in helices:
            if not line.strip() or '(' not in line:
                continue
            
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            
            structure = parts[0]
            
            if simp_pattern and re.search(simp_pattern, structure):
                continue
            
            if len(parts) == 3:
                energy_match = re.search(r'(-?\d+\.\d+)', parts[1])
                if not energy_match:
                    continue
                energy = float(energy_match.group(1))
                start = int(parts[2])
            else:
                energy_match = re.search(r'(-?\d+\.\d+)', parts[2])
                if not energy_match:
                    continue
                energy = float(energy_match.group(1))
                start = int(parts[3])
            
            if start >= self.TMminenergy[2]:
                continue
            
            length = len(structure)
            end = start + length - 1
            
            if end <= self.TMminenergy[2] + 5:
                continue
            
            if length <= 20:
                continue
            
            results.append([structure, energy, start, length, end, energy/length])
        
        if results:
            results.sort(key=lambda x: x[1])
            return results[0]
        return None
    
    def find_P1(self, P1seq):
        """Поиск P1 (как в Perl)"""
        helices = self.run_rnalfold(P1seq, self.seq_len)
        results = []
        
        for line in helices:
            if not line.strip() or '(' not in line:
                continue
            
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            
            structure = parts[0]
            
            if len(parts) == 3:
                energy_match = re.search(r'(-?\d+\.\d+)', parts[1])
                if not energy_match:
                    continue
                energy = float(energy_match.group(1))
                start = int(parts[2])
            else:
                energy_match = re.search(r'(-?\d+\.\d+)', parts[2])
                if not energy_match:
                    continue
                energy = float(energy_match.group(1))
                start = int(parts[3])
            
            length = len(structure)
            end = start + length - 1
            
            if start >= self.ATminenergy[2]:
                continue
            
            if not (end > self.ATminenergy[2] + 5 and end < self.TMminenergy[2]):
                continue
            
            results.append([structure, energy, start, length, end])
        
        if results:
            results.sort(key=lambda x: x[3], reverse=True)
            return results[0]
        return None
    
    def avgProb(self, type_prefix, region_start, region_end):
        """Читает вероятности из PS файлов"""
        sum_prob = 0
        count = 0
        SLsum = 0
        SLcount = 0
        self.allmul = 1
        self.SLmul = 1
        
        # Имена файлов (как создает RNAfold 2.4.17)
        file_id = f"{type_prefix}_{self.name}_{self.ID}"
        ps_file = os.path.join(self.tmpdir, f"{file_id}_ss.ps")
        dp_file = os.path.join(self.tmpdir, f"{file_id}_dp.ps")
        
        # Регистрируем файлы для очистки
        self.register_ps_file(ps_file)
        self.register_ps_file(dp_file)
        
        if self.verbose:
            print(f"  Looking for PS file: {os.path.basename(ps_file)}")
            print(f"  Looking for DP file: {os.path.basename(dp_file)}")
            print(f"  PS exists: {os.path.exists(ps_file)}")
            print(f"  DP exists: {os.path.exists(dp_file)}")
        
        if not os.path.exists(ps_file) or not os.path.exists(dp_file):
            if self.verbose:
                print(f"  Warning: PS files not found for {file_id}")
            return
        
        # Читаем пары из ss файла
        pairs = []
        try:
            with open(ps_file, 'r') as f:
                in_pairs = False
                for line in f:
                    if '/pairs' in line:
                        in_pairs = True
                        continue
                    if in_pairs:
                        match = re.search(r'\[(\d+)\s+(\d+)\]', line)
                        if match:
                            pairs.append((int(match.group(1)), int(match.group(2))))
                        elif ']' in line:
                            break
        except Exception as e:
            if self.verbose:
                print(f"  Error reading PS file: {e}")
            return
        
        if self.verbose:
            print(f"  Found {len(pairs)} pairs in SS file")
        
        # Читаем вероятности из dp файла
        for l, r in pairs:
            try:
                with open(dp_file, 'r') as f:
                    for line in f:
                        if line.startswith(f"{l} {r} "):
                            parts = line.strip().split()
                            if len(parts) >= 3:
                                try:
                                    prob = float(parts[2])
                                    sum_prob += prob
                                    self.allmul *= prob
                                    count += 1
                                    
                                    if region_start <= l <= region_end:
                                        SLsum += prob
                                        self.SLmul *= prob
                                        SLcount += 1
                                except ValueError:
                                    continue
            except Exception as e:
                continue
        
        if count > 0:
            self.allavg = sum_prob / count
        if SLcount > 0:
            self.SLavg = SLsum / SLcount
        
        if self.verbose:
            print(f"  Found {count} pairs in DP file, {SLcount} in SL region")
    
    def extract_from_sequence(self, seq_id, sequence):
        # Очищаем ID от проблемных символов для имен файлов
        self.ID = re.sub(r'[^\w\.-]', '_', seq_id)
        self.seq = sequence.upper().replace('T', 'U')
        self.seq_len = len(self.seq)
        
        # Очищаем список PS файлов для новой последовательности
        self.current_ps_files = []
        
        results = {'ID': seq_id, 'seq': sequence}
        
        if self.verbose:
            print(f"\nProcessing {seq_id}")
            print(f"  Sanitized ID: {self.ID}")
            print(f"  Sequence length: {self.seq_len}")
            print(f"  First 50 nt: {self.seq[:50]}")
        
        # --- ПОИСК ТЕРМИНАТОРА ---
        if self.p_findterm:
            self.TMminenergy = self.find_term_noseq(self.seq)
        else:
            polyU_match = re.search(r'(U{3,}(.{0,2}U+){0,3}.{0,5}$)', self.seq)
            if not polyU_match:
                results['status'] = 'Could not find terminator'
                return results
            
            noUseq = self.seq[:polyU_match.start()]
            self.TMminenergy = self.find_term(noUseq)
        
        if not self.TMminenergy:
            results['status'] = 'could not find terminator'
            return results
        
        # Парсинг стеблей
        stem_match = re.search(r'(?P<stem3>\(+)(?P<loop34>\.+)(?P<stem4>\)+)', self.TMminenergy[0])
        if stem_match:
            self.stem3_len = len(stem_match.group('stem3'))
            self.loop34_len = len(stem_match.group('loop34'))
            self.stem4_len = len(stem_match.group('stem4'))
        
        # --- ПОИСК АНТИТЕРМИНАТОРА ---
        no4seq = self.seq[:self.TMminenergy[4] - self.stem4_len + 1]
        self.ATminenergy = self.find_antiterminator(no4seq)
        
        if not self.ATminenergy:
            results['status'] = 'No antiterminator was found'
            return results
        
        # --- ПОИСК P1 ---
        longestP1 = ["No P1 was found", 0, 0, 0, 0]
        if self.p_P1:
            anti_match = re.search(r'\(\.+\)', self.ATminenergy[0])
            if anti_match:
                P1seq = self.seq[:self.ATminenergy[2] + anti_match.start()]
                p1_result = self.find_P1(P1seq)
                if p1_result:
                    longestP1 = p1_result
        
        # --- СОЗДАЕМ CONSTRAINTS ---
        if longestP1[0] == "No P1 was found":
            TMconstraint = '.' * (self.TMminenergy[2] - 1) + \
                          self.TMminenergy[0] + \
                          'x' * (self.seq_len - self.TMminenergy[4])
        else:
            TMconstraint = '.' * (longestP1[2] - 1) + \
                          longestP1[0] + \
                          '.' * (self.TMminenergy[2] - longestP1[4] - 1) + \
                          self.TMminenergy[0] + \
                          'x' * (self.seq_len - self.TMminenergy[4])
        
        ATconstraint = '.' * (self.ATminenergy[2] - 1) + \
                      self.ATminenergy[0] + \
                      'x' * (self.seq_len - self.ATminenergy[4])
        
        # --- ПОЛУЧАЕМ ПОСЛЕДОВАТЕЛЬНОСТИ ---
        TMseq = self.seq[self.TMminenergy[2]-1:self.TMminenergy[2]-1+self.TMminenergy[3]]
        ATseq = self.seq[self.ATminenergy[2]-1:self.ATminenergy[2]-1+self.ATminenergy[3]]
        
        # ========== ЭНЕРГИИ КАК В PERL ==========
        G34_rnalfold = self.TMminenergy[1]
        G23_rnalfold = self.ATminenergy[1]
        GP1_rnalfold = longestP1[1]
        
        if self.verbose:
            print(f"  G34 (RNALfold): {G34_rnalfold}")
            print(f"  G23 (RNALfold): {G23_rnalfold}")
            print(f"  GP1 (RNALfold): {GP1_rnalfold}")
        
        # --- ФОЛДИНГ С CONSTRAINTS (для Gfold34 и Gfold23) ---
        self.fold_type = "TM"
        TMfold = self.run_rnafold(self.seq, TMconstraint)
        
        self.fold_type = "AT"
        ATfold = self.run_rnafold(self.seq, ATconstraint)
        
        # Парсим энергии из RNAfold с constraints
        GTMfold = self._parse_energy(TMfold)
        GATfold = self._parse_energy(ATfold)
        
        # Парсим diversity
        freq_TM, div_TM = self._parse_diversity(TMfold, 5)
        freq_AT, div_AT = self._parse_diversity(ATfold, 5)
        
        # --- ВЕРОЯТНОСТИ ДЛЯ TM ---
        self.allavg = 0
        self.SLavg = 0
        self.allmul = 1
        self.SLmul = 1
        self.avgProb("TM", self.TMminenergy[2], self.TMminenergy[4])
        TMallavg = self.allavg
        TMSLavg = self.SLavg
        TMallmul = self.allmul
        TMSLmul = self.SLmul
        
        # --- ВЕРОЯТНОСТИ ДЛЯ AT ---
        self.allavg = 0
        self.SLavg = 0
        self.allmul = 1
        self.SLmul = 1
        self.avgProb("AT", self.ATminenergy[2], self.ATminenergy[4])
        
        # --- НАТИВНЫЙ ФОЛДИНГ ---
        self.fold_type = "naive"
        naivefold = self.run_rnafold(self.seq)
        Gnaive = self._parse_energy(naivefold)
        freq_naive, div_naive = self._parse_diversity(naivefold, 4)
        
        P1seq_out = self.seq[longestP1[2]-1:longestP1[2]-1+longestP1[3]] if longestP1[2] > 0 else "N/A"
        
        # ========== ФОРМИРУЕМ РЕЗУЛЬТАТЫ ==========
        results.update({
            # Терминатор
            'TM': self.TMminenergy[0],
            'TM.seq': TMseq,
            'start34': self.TMminenergy[2],
            'len34': self.TMminenergy[3],
            'end34': self.TMminenergy[4],
            'G34': G34_rnalfold,
            'G34.len': G34_rnalfold / self.TMminenergy[3] if self.TMminenergy[3] != 0 else 0,
            'Gfold34': GTMfold,
            'Gfold34.len': GTMfold / self.seq_len if self.seq_len != 0 else 0,
            'freq_MFE34': freq_TM,
            'diversity34': div_TM,
            'avg_prob34': TMallavg,
            'avg_sl34_prob': TMSLavg,
            'mul_prob34': TMallmul,
            'mul_sl34_prob': TMSLmul,
            
            # Антитерминатор
            'AT': self.ATminenergy[0],
            'AT.seq': ATseq,
            'start23': self.ATminenergy[2],
            'len23': self.ATminenergy[3],
            'end23': self.ATminenergy[4],
            'G23': G23_rnalfold,
            'G23.len': G23_rnalfold / self.ATminenergy[3] if self.ATminenergy[3] != 0 else 0,
            'Gfold23': GATfold,
            'Gfold23.len': GATfold / self.seq_len if self.seq_len != 0 else 0,
            'freq_MFE23': freq_AT,
            'diversity23': div_AT,
            'avg_prob23': self.allavg,
            'avg_sl23_prob': self.SLavg,
            'mul_prob23': self.allmul,
            'mul_sl23_prob': self.SLmul,
            
            # P1
            'P1': longestP1[0],
            'P1.seq': P1seq_out,
            'start': longestP1[2],
            'len': longestP1[3],
            'end': longestP1[4],
            'GP1': GP1_rnalfold,
            'GP1.len': GP1_rnalfold / self.seq_len if self.seq_len != 0 else 0,
            
            # Сравнения
            'overlap': self.ATminenergy[4] - self.TMminenergy[2] - 1,
            'ddG': GATfold - GTMfold,
            'fcG': GATfold / GTMfold if GTMfold != 0 else 0,
            'ddG.SL': G23_rnalfold - G34_rnalfold,
            'fcG.SL': G23_rnalfold / G34_rnalfold if G34_rnalfold != 0 else 0,
            
            # Нативный фолд
            'G': Gnaive,
            'fr': freq_naive,
            'di': div_naive,
            'Gfold23.G': GATfold / Gnaive if Gnaive != 0 else 0,
            'Gfold23.G.1': GATfold - Gnaive,
            'Gfold34.G': GTMfold / Gnaive if Gnaive != 0 else 0,
            'Gfold34.G.1': GTMfold - Gnaive,
            
            # Вероятностные соотношения
            'dprob': self.allavg / TMallavg if TMallavg != 0 else 0,
            'dsl_prob': self.SLavg / TMSLavg if TMSLavg != 0 else 0,
            'd_mul_prob': self.allmul / TMallmul if TMallmul != 0 else 0,
            'dsl_mul_prob': self.SLmul / TMSLmul if TMSLmul != 0 else 0,
            
            # Структуры в dot-bracket
            'Tmfold': TMfold[2] if len(TMfold) > 2 else "",
            'Atfold': ATfold[2] if len(ATfold) > 2 else "",
            
            'status': 'OK'
        })
        
        if self.verbose:
            print(f"  G34: {results['G34']:.2f}, G23: {results['G23']:.2f}")
        
        # Очищаем PS файлы после обработки последовательности
        self.cleanup_current_ps_files()
        
        return results
    
    def _parse_energy(self, fold_output):
        """Парсит энергию из вывода RNAfold"""
        for line in fold_output:
            if '(' in line and ')' in line:
                match = re.search(r'(-?\d+\.\d+)', line)
                if match:
                    return float(match.group(1))
        return -999.0
    
    def _parse_diversity(self, fold_output, line_idx):
        """Парсит frequency и diversity из вывода RNAfold"""
        freq = 0.0
        div = 0.0
        
        if len(fold_output) > line_idx:
            # Frequency
            freq_match = re.search(r'(\d+(?:\.\d+)?(?:e-?\d+)?)\s*;', fold_output[line_idx])
            if freq_match:
                try:
                    freq = float(freq_match.group(1))
                except ValueError:
                    freq = 0.0
            
            # Diversity
            div_match = re.search(r';.+?(\d+(?:\.\d+)?)', fold_output[line_idx])
            if div_match:
                try:
                    div = float(div_match.group(1))
                except ValueError:
                    div = 0.0
        
        return freq, div


def process_fasta_file(fasta_file, tmpdir="./", name="temp",
                       p_P1=1, p_simpAT=1, p_limitAT=1, p_findterm=0,
                       verbose=False, cleanup=True):
    """Обработка FASTA файла"""
    
    # ДИАГНОСТИКА: проверяем входной файл
    print(f"\n🔍 ДИАГНОСТИКА:")
    print(f"  Входной файл: {fasta_file}")
    print(f"  Файл существует: {os.path.exists(fasta_file)}")
    
    if os.path.exists(fasta_file):
        print(f"  Размер файла: {os.path.getsize(fasta_file)} байт")
        
        # Показываем первые несколько строк файла
        print(f"  Первые строки файла:")
        with open(fasta_file, 'r') as f:
            for i, line in enumerate(f):
                if i < 5:
                    print(f"    [{i}] {line.strip()}")
                else:
                    break
    
    # Считаем количество записей в FASTA
    try:
        records = list(SeqIO.parse(fasta_file, "fasta"))
        print(f"  Найдено записей в FASTA: {len(records)}")
        if len(records) > 0:
            print(f"  Первый ID: {records[0].id}")
            print(f"  Длина первой seq: {len(records[0].seq)}")
    except Exception as e:
        print(f"  ОШИБКА при чтении FASTA: {e}")
        return pd.DataFrame()
    
    os.makedirs(tmpdir, exist_ok=True)
    
    if not tmpdir.endswith('/'):
        tmpdir = tmpdir + '/'
    
    fasta_path = tmpdir + f"{name}.fasta"
    print(f"  Временный FASTA: {fasta_path}")
    
    # Копируем входной файл во временную директорию
    with open(fasta_path, 'w') as f:
        for record in records:
            f.write(f">{record.id}\n{str(record.seq)}\n")
    
    if verbose:
        print(f"FASTA файл сохранен: {fasta_path}")
    
    extractor = PASIFICExtractor(tmpdir, name, p_P1, p_simpAT, p_limitAT, p_findterm, verbose, cleanup)
    
    results = []
    
    for record in SeqIO.parse(fasta_path, "fasta"):
        if verbose:
            print(f"\n{'='*60}")
            print(f"Processing {record.id}")
            print(f"{'='*60}")
        feats = extractor.extract_from_sequence(record.id, str(record.seq))
        results.append(feats)
        if verbose and feats['status'] == 'OK':
            print(f"  ✓ G34: {feats['G34']:.2f}, G23: {feats['G23']:.2f}")
        elif verbose:
            print(f"  ✗ Status: {feats['status']}")
    
    # Закрываем экстрактор
    extractor.close()
    
    # Удаляем временный FASTA файл
    if cleanup and os.path.exists(fasta_path):
        try:
            os.remove(fasta_path)
            if verbose:
                print(f"\n🧹 Удален временный FASTA: {os.path.basename(fasta_path)}")
        except OSError as e:
            if verbose:
                print(f"  Ошибка удаления {fasta_path}: {e}")
    
    df = pd.DataFrame(results)
    return df


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='PASIFIC feature extractor - точная копия Perl версии')
    parser.add_argument('input_fasta', help='Input FASTA file')
    parser.add_argument('-o', '--output', default='features.csv', help='Output CSV file')
    parser.add_argument('--tmpdir', default='./', help='Temporary directory (default: ./)')
    parser.add_argument('--name', default='temp', help='Prefix name (default: temp)')
    parser.add_argument('--p_P1', type=int, default=1, help='Search for P1 (0/1)')
    parser.add_argument('--p_simpAT', type=int, default=1, help='Require simple antiterminator (0/1)')
    parser.add_argument('--p_limitAT', type=int, default=1, help='Limit antiterminator length (0/1)')
    parser.add_argument('--p_findterm', type=int, default=0, help='Find terminator mode: 1=unknown end, 0=known end with polyU (default: 0)')
    parser.add_argument('--no-cleanup', action='store_false', dest='cleanup', help='Don\'t cleanup temporary files')
    parser.add_argument('-v', '--verbose', action='store_true', help='Verbose output')
    
    args = parser.parse_args()
    
    print(f"Running with parameters:")
    print(f"  tmpdir: {args.tmpdir}")
    print(f"  name: {args.name}")
    print(f"  p_P1: {args.p_P1}")
    print(f"  p_simpAT: {args.p_simpAT}")
    print(f"  p_limitAT: {args.p_limitAT}")
    print(f"  p_findterm: {args.p_findterm}")
    print(f"  cleanup: {args.cleanup}")
    print()
    
    df = process_fasta_file(
        args.input_fasta,
        tmpdir=args.tmpdir,
        name=args.name,
        p_P1=args.p_P1,
        p_simpAT=args.p_simpAT,
        p_limitAT=args.p_limitAT,
        p_findterm=args.p_findterm,
        verbose=args.verbose,
        cleanup=args.cleanup
    )
    
    df.to_csv(args.output, index=False)
    print(f"\n✅ Saved {len(df)} sequences to {args.output}")
    
    # Проверяем, что DataFrame не пустой перед подсчетом статистики
    if len(df) > 0:
        if 'status' in df.columns:
            success = len(df[df['status'] == 'OK'])
            total = len(df)
            print(f"📊 Success rate: {success}/{total} ({100*success/total:.1f}%)")
        else:
            print(f"📊 No status column in output")
    else:
        print(f"📊 No sequences processed")