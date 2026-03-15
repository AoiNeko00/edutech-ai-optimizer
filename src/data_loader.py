"""데이터 로더(data loader) — 파일 확장자를 자동 감지하여 적절한 방식으로 로드한다."""
import os
import json
from pathlib import Path


def detect_and_load(file_path: str):
    """파일 확장자(extension)를 감지하여 적절한 로더로 데이터를 반환한다."""
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext in ('.csv', '.tsv'):
        return load_csv(file_path, delimiter='\t' if ext == '.tsv' else ',')
    elif ext in ('.json', '.jsonl'):
        return load_json(file_path)
    elif ext in ('.xlsx', '.xls'):
        return load_excel(file_path)
    elif ext == '.parquet':
        return load_parquet(file_path)
    elif ext == '.txt':
        return load_text(file_path)
    elif ext == '.pdf':
        return load_pdf(file_path)
    elif ext in ('.png', '.jpg', '.jpeg', '.gif', '.bmp'):
        return load_image(file_path)
    elif ext == '.db':
        return load_sqlite(file_path)
    else:
        print(f"[경고] 지원하지 않는 형식: {ext}")
        return load_text(file_path)


def load_csv(file_path: str, delimiter: str = ','):
    """CSV/TSV 파일을 pandas DataFrame으로 로드한다."""
    import pandas as pd
    df = pd.read_csv(file_path, delimiter=delimiter)
    print(f"[CSV] shape: {df.shape}, columns: {list(df.columns)}")
    return df


def load_json(file_path: str):
    """JSON/JSONL 파일을 로드한다. 배열이면 DataFrame, 객체이면 dict를 반환한다."""
    import pandas as pd
    path = Path(file_path)

    if path.suffix == '.jsonl':
        df = pd.read_json(file_path, lines=True)
        print(f"[JSONL] shape: {df.shape}")
        return df

    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if isinstance(data, list):
        df = pd.DataFrame(data)
        print(f"[JSON Array] shape: {df.shape}")
        return df

    print(f"[JSON Object] keys: {list(data.keys())}")
    return data


def load_excel(file_path: str):
    """엑셀(Excel) 파일의 모든 시트를 로드한다. 시트가 하나면 단일 DataFrame을 반환한다."""
    import pandas as pd
    sheets = pd.read_excel(file_path, sheet_name=None)
    for name, df in sheets.items():
        print(f"[Excel] sheet '{name}': shape {df.shape}")
    if len(sheets) == 1:
        return list(sheets.values())[0]
    return sheets


def load_parquet(file_path: str):
    """파케이(Parquet) 파일을 pandas DataFrame으로 로드한다."""
    import pandas as pd
    df = pd.read_parquet(file_path)
    print(f"[Parquet] shape: {df.shape}")
    return df


def load_text(file_path: str):
    """텍스트(text) 파일의 전체 내용을 문자열로 로드한다."""
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    lines = content.strip().split('\n')
    print(f"[Text] {len(lines)} lines, {len(content)} chars")
    return content


def load_pdf(file_path: str):
    """PDF 파일에서 텍스트를 추출하여 문자열로 반환한다."""
    import pdfplumber
    pages = []
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                pages.append(text)
    print(f"[PDF] {len(pages)} pages")
    return '\n\n'.join(pages)


def load_image(file_path: str):
    """이미지(image) 파일을 PIL Image 객체로 로드한다."""
    from PIL import Image
    img = Image.open(file_path)
    print(f"[Image] size: {img.size}, mode: {img.mode}")
    return img


def load_sqlite(file_path: str):
    """SQLite DB의 모든 테이블을 DataFrame으로 로드한다. 테이블이 하나면 단일 DataFrame을 반환한다."""
    import sqlite3
    import pandas as pd
    conn = sqlite3.connect(file_path)
    tables = pd.read_sql("SELECT name FROM sqlite_master WHERE type='table'", conn)
    result = {}
    for table_name in tables['name']:
        df = pd.read_sql(f"SELECT * FROM [{table_name}]", conn)
        print(f"[SQLite] table '{table_name}': shape {df.shape}")
        result[table_name] = df
    conn.close()
    if len(result) == 1:
        return list(result.values())[0]
    return result


def quick_eda(df):
    """DataFrame의 기본 통계와 구조를 빠르게 출력하는 탐색적 데이터 분석(EDA)을 수행한다."""
    import pandas as pd
    if not isinstance(df, pd.DataFrame):
        print("[경고] DataFrame이 아닙니다")
        return

    print("=" * 60)
    print(f"Shape: {df.shape}")
    print(f"\nDtypes:\n{df.dtypes}")
    print(f"\nNull counts:\n{df.isnull().sum()}")
    print(f"\nDescribe:\n{df.describe()}")
    print(f"\nHead:\n{df.head()}")
    print("=" * 60)


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1:
        data = detect_and_load(sys.argv[1])
        if hasattr(data, 'shape'):
            quick_eda(data)
