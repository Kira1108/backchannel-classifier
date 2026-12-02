"""Read labeled workbooks without changing them; isolate related examples."""
from pathlib import Path
import re
import unicodedata
from openpyxl import load_workbook


def normalize(text: str) -> str:
    # Keep all words, including negation and discourse markers.
    text = unicodedata.normalize('NFKC', text).lower()
    return ''.join(c for c in text if not c.isspace() and not unicodedata.category(c).startswith('P'))


def read_samples(path: Path, sheet: str = '样本') -> tuple[list[dict], dict]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        values = iter(workbook[sheet].values)
        header = next(values)
        if not {'id', 'text', 'label'} <= set(header):
            raise ValueError('需要 id、text、label 列')
        rows, excluded = [], 0
        seen_ids = set()
        for line, values in enumerate(values, 2):
            row = dict(zip(header, values))
            if not row.get('id'):
                continue
            if row['id'] in seen_ids:
                raise ValueError(f'第 {line} 行重复 ID：{row["id"]}')
            seen_ids.add(row['id'])
            if row.get('review_status') in ('排除', 'excluded'):
                excluded += 1
                continue
            label = row.get('human_label')
            row['label_origin'] = 'human_label' if label is not None else 'label'
            if label is None:
                label = row['label']
            if label not in (0, 1) or not isinstance(label, (int, float)):
                raise ValueError(f'第 {line} 行标签必须为数字 0 或 1')
            if not isinstance(row['text'], str) or not normalize(row['text']):
                raise ValueError(f'第 {line} 行文本为空')
            row['target'] = int(label)
            row['normalized_text'] = normalize(row['text'])
            rows.append(row)
        if not rows:
            raise ValueError('没有训练样本')
        labels = {}
        for row in rows:
            text = row['normalized_text']
            if text in labels and labels[text] != row['target']:
                raise ValueError(f'同文本标签冲突：{row["text"]}')
            labels[text] = row['target']
        return rows, {'excluded': excluded, 'human_labeled': sum(r['label_origin']=='human_label' for r in rows),
                      'unreviewed': sum(r.get('review_status') in (None, '待审核', 'pending') for r in rows),
                      'normalized_duplicates': len(rows)-len(labels)}
    finally:
        workbook.close()


def assign_groups(rows: list[dict]) -> list[str]:
    """Union group IDs, utterance IDs and identical normalized texts."""
    parents = list(range(len(rows)))
    def find(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    seen = {}
    for i, row in enumerate(rows):
        keys = [('text', row['normalized_text'])]
        for column in ('group_id', 'utterance_id'):
            if row.get(column):
                keys.append((column, str(row[column])))
        for key in keys:
            if key in seen:
                parents[find(i)] = find(seen[key])
            else:
                seen[key] = i
    return [f'G{find(i):05d}' for i in range(len(rows))]

