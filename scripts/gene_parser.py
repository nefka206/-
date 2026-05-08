# Ячейка 1: Парсинг ID-строки
import pandas as pd
import re

# --- НАСТРОЙКИ ---
# Укажите путь к вашей таблице с предсказаниями
input_file = "pred.csv"  # или "predictions.csv"
# Укажите название колонки, где хранится ID
id_column = "ID"
# Укажите выходной файл
output_file = "parsed_predictions.csv"

# --- Функция парсинга одной строки ---
def parse_id_string(id_string):
    """
    Парсит строку формата: CP009273.1:125833-125934(+)|EscherichiaColi|1
    Возвращает словарь с компонентами
    """
    # Регулярное выражение для разбора
    # Группы: (accession):(start)-(end)(chain)|(organism)|(number)
    pattern = r'([^:]+):(\d+)-(\d+)(\([+-]\))\|([^|]+)\|(\d+)'
    match = re.match(pattern, id_string)

    if match:
        accession = match.group(1)      # CP009273.1
        start = int(match.group(2))     # 125833
        end = int(match.group(3))       # 125934
        chain = match.group(4)          # (+) или (-)
        organism = match.group(5)       # EscherichiaColi
        example_id = match.group(6)     # 1

        # Очищаем организм: возвращаем пробелы
        organism_clean = organism.replace('Coli', ' coli') if 'Coli' in organism else organism

        return {
            'accession': accession,
            'start_original': start,
            'end_original': end,
            'chain': chain,
            'organism': organism_clean,
            'example_id': example_id,
            # Вариант 1: скорректированные координаты (левая граница -200, правая -50)
            'start_adjusted': start - 200 + 1 if chain == '(+)' else end - 200 + 1,
            'end_adjusted': end - 50 if chain == '(+)' else start - 50,
        }
    else:
        # Если формат не распознан
        return {
            'accession': None,
            'start_original': None,
            'end_original': None,
            'chain': None,
            'organism': None,
            'example_id': None,
            'start_adjusted': None,
            'end_adjusted': None,
        }

# --- Чтение и обработка ---
print("📂 Загружаю файл...")
if input_file.endswith('.xlsx'):
    df = pd.read_excel(input_file)
else:
    df = pd.read_csv(input_file)

print(f"✅ Загружено {len(df)} записей")
print(f"📋 Колонки в файле: {list(df.columns)}")

# Проверяем, есть ли колонка с ID
if id_column not in df.columns:
    raise KeyError(f"Колонка '{id_column}' не найдена. Доступные колонки: {list(df.columns)}")

# Применяем парсинг
print("🔍 Парсинг ID-строк...")
parsed_info = df[id_column].apply(parse_id_string)
parsed_df = pd.DataFrame(parsed_info.tolist())

# Объединяем с исходными данными
result_df = pd.concat([df, parsed_df], axis=1)

# --- Вывод результата в консоль для проверки ---
print("\n" + "="*80)
print("📊 ПЕРВЫЕ 5 РЕЗУЛЬТАТОВ ПАРСИНГА:")
print("="*80)
display_cols = ['example_id', 'accession', 'start_original', 'end_original', 'chain', 'start_adjusted', 'end_adjusted']
print(result_df[display_cols].head(10))

# --- Сохранение результата ---
print(f"\n💾 Сохраняю результат в {output_file}")
if output_file.endswith('.xlsx'):
    result_df.to_excel(output_file, index=False)
else:
    result_df.to_csv(output_file, index=False)
print("✅ Готово!")

# --- Дополнительно: список уникальных штаммов для скачивания ---
print("\n" + "="*80)
print("📋 УНИКАЛЬНЫЕ ШТАММЫ ДЛЯ СКАЧИВАНИЯ GFF3:")
print("="*80)
unique_accessions = result_df['accession'].dropna().unique()
for acc in sorted(unique_accessions):
    print(f"  - {acc}")
print(f"\nВсего уникальных штаммов: {len(unique_accessions)}")