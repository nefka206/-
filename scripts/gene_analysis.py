# Полный анализ для всех штаммов
import pandas as pd
import os
import re
from pathlib import Path

# --- НАСТРОЙКИ ---
input_file = "parsed_predictions.csv"  # файл с предсказаниями
gff3_dir = "gff3_files"                # папка с GFF3 файлами
output_file = "summary_all_shuttles.csv"

# --- 1. Загружаем предсказания ---
print("="*80)
print("🔬 АНАЛИЗ ДЛЯ ВСЕХ ШТАММОВ")
print("="*80)

df = pd.read_csv(input_file)
print(f"\n📂 Загружено предсказаний: {len(df)}")

# Очищаем данные
df = df.dropna(subset=['accession', 'start_adjusted', 'end_adjusted'])
df['start_adjusted'] = df['start_adjusted'].astype(int)
df['end_adjusted'] = df['end_adjusted'].astype(int)
df['chain'] = df['chain'].str.strip('()')

print(f"✅ После очистки: {len(df)} записей")
print(f"📋 Уникальных штаммов: {df['accession'].nunique()}")

# --- 2. Функция загрузки генов из GFF3 ---
def load_genes_from_gff(gff_path):
    """Загружает все CDS и gene из GFF3 файла"""
    genes = []
    if not os.path.exists(gff_path):
        print(f"  ⚠️ Файл не найден: {gff_path}")
        return genes

    try:
        with open(gff_path, 'r') as f:
            for line in f:
                if line.startswith('#') or not line.strip():
                    continue
                parts = line.strip().split('\t')
                if len(parts) < 9:
                    continue

                ftype = parts[2]
                if ftype in ['CDS', 'gene']:
                    start = int(parts[3])
                    end = int(parts[4])
                    strand = parts[6]
                    attrs = parts[8]

                    # Извлекаем имя гена
                    gene_name = ''
                    locus_tag = ''
                    product = ''

                    gene_match = re.search(r'gene=([^;]+)', attrs)
                    if gene_match:
                        gene_name = gene_match.group(1)

                    locus_match = re.search(r'locus_tag=([^;]+)', attrs)
                    if locus_match:
                        locus_tag = locus_match.group(1)

                    product_match = re.search(r'product=([^;]+)', attrs)
                    if product_match:
                        product = product_match.group(1)

                    name = gene_name or locus_tag or product or 'unknown'

                    genes.append({
                        'start': start,
                        'end': end,
                        'strand': strand,
                        'name': name,
                        'locus_tag': locus_tag,
                        'product': product,
                        'type': ftype
                    })

        genes.sort(key=lambda x: x['start'])
        return genes
    except Exception as e:
        print(f"  ❌ Ошибка загрузки {gff_path}: {e}")
        return []

# --- 3. Сканируем GFF3 файлы в папке ---
print("\n📁 Поиск GFF3 файлов в папке...")
gff_files = {}
for f in os.listdir(gff3_dir):
    if f.endswith(('.gff', '.gff3', '.gff.gz')):
        # Извлекаем accession из имени файла
        acc = f.replace('.gff', '').replace('.gff3', '').replace('.gz', '')
        # Пробуем найти соответствие с нашими accession
        for known_acc in df['accession'].unique():
            if known_acc in acc or acc in known_acc:
                gff_files[known_acc] = os.path.join(gff3_dir, f)
                break

        # Если не нашли по имени, пробуем по содержимому (медленнее)
        if known_acc not in gff_files:
            gff_files[known_acc] = os.path.join(gff3_dir, f)

print(f"✅ Найдено GFF3 файлов: {len(gff_files)}")
for acc, path in gff_files.items():
    print(f"   {acc} -> {os.path.basename(path)}")

# --- 4. Анализируем каждый accession ---
print("\n🔍 Анализирую каждый штамм...")
print("-"*60)

all_results = []

for accession in df['accession'].unique():
    print(f"\n📌 Штамм: {accession}")

    # Находим GFF3 файл
    gff_path = gff_files.get(accession)
    if not gff_path:
        # Пробуем найти по частичному совпадению
        for acc, path in gff_files.items():
            if accession in acc or acc in accession:
                gff_path = path
                break

    if not gff_path:
        print(f"  ❌ GFF3 файл не найден для {accession}")
        continue

    print(f"  📁 Файл: {os.path.basename(gff_path)}")

    # Загружаем гены
    genes = load_genes_from_gff(gff_path)
    print(f"  📊 Загружено генов: {len(genes)}")

    if len(genes) == 0:
        print(f"  ⚠️ Нет аннотаций в файле")
        continue

    # Фильтруем предсказания для этого штамма
    acc_df = df[df['accession'] == accession]
    print(f"  🎯 Предсказаний: {len(acc_df)}")

    for _, row in acc_df.iterrows():
        start = row['start_adjusted']
        end = row['end_adjusted']
        chain = row['chain']
        organism = row.get('organism', 'Unknown')

        # Находим перекрывающиеся гены
        overlapping_genes = []
        for gene in genes:
            if gene['start'] <= end and gene['end'] >= start:
                overlapping_genes.append(gene)

        # Находим следующий ген
        next_gene = None
        next_gene_distance = None
        for gene in genes:
            if gene['start'] > end:
                dist = gene['start'] - end
                if next_gene is None or dist < next_gene_distance:
                    next_gene = gene
                    next_gene_distance = dist

        # Находим предыдущий ген
        prev_gene = None
        prev_gene_distance = None
        for gene in genes:
            if gene['end'] < start:
                dist = start - gene['end']
                if prev_gene is None or dist < prev_gene_distance:
                    prev_gene = gene
                    prev_gene_distance = dist

        # Форматируем вывод
        if overlapping_genes:
            overlap_str = "; ".join([f"{g['name']} [{g['strand']}]" for g in overlapping_genes[:3]])
            if len(overlapping_genes) > 3:
                overlap_str += f" и ещё {len(overlapping_genes)-3}"
        else:
            overlap_str = "None"

        next_gene_str = f"{next_gene['name']} [{next_gene['strand']}]" if next_gene else "None"
        prev_gene_str = f"{prev_gene['name']} [{prev_gene['strand']}]" if prev_gene else "None"

        all_results.append({
            'organism': organism,
            'strain': accession,
            'start': start,
            'end': end,
            'length': end - start + 1,
            'chain': chain,
            'overlapping_genes': overlap_str,
            'next_gene': next_gene_str,
            'distance_to_next_gene': next_gene_distance,
            'prev_gene': prev_gene_str,
            'distance_to_prev_gene': prev_gene_distance,
            'original_start': row.get('start_original', None),
            'original_end': row.get('end_original', None),
        })

# --- 5. Сохраняем результат ---
result_df = pd.DataFrame(all_results)
result_df.to_csv(output_file, index=False)

print("\n" + "="*80)
print("📊 ИТОГОВАЯ ТАБЛИЦА СОХРАНЕНА")
print("="*80)
print(f"💾 Файл: {output_file}")
print(f"📋 Всего записей: {len(result_df)}")
print(f"📋 Уникальных штаммов в результате: {result_df['strain'].nunique()}")

# --- 6. Статистика по штаммам ---
print("\n📈 СТАТИСТИКА ПО ШТАММАМ:")
print("-"*60)

for strain in result_df['strain'].unique():
    strain_df = result_df[result_df['strain'] == strain]
    intergenic = strain_df[strain_df['overlapping_genes'] == 'None']
    print(f"  {strain}: {len(intergenic)}/{len(strain_df)} межгенных ({len(intergenic)/len(strain_df)*100:.0f}%)")

# --- 7. Список межгенных кандидатов ---
print("\n✅ МЕЖГЕННЫЕ КАНДИДАТЫ (хорошие для аттенюаторов):")
print("-"*60)

intergenic_all = result_df[result_df['overlapping_genes'] == 'None']
if len(intergenic_all) > 0:
    for _, row in intergenic_all.iterrows():
        print(f"  {row['strain']}: {row['start']}-{row['end']} [{row['chain']}] -> {row['next_gene']} (расст: {row['distance_to_next_gene']} нт)")
else:
    print("  Нет межгенных кандидатов")

print("\n🎉 ГОТОВО!")