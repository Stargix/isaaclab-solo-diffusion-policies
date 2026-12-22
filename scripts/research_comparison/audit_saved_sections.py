"""Summarize saved section outcomes without treating missing samples as errors."""
import argparse
import json
from collections import Counter
from pathlib import Path


def summarize(attempts):
    groups = {}
    seen = set()
    for row in attempts:
        key = (row['actor'], tuple(row['condition']))
        if key in seen:
            raise ValueError(f'duplicate actor/condition: {key}')
        seen.add(key)
        profile = row['condition'][3]
        cohort = 'repeated' if profile.startswith('repeat_') else 'core'
        group = groups.setdefault((row['actor'], cohort), Counter())
        sections = row['sections']
        missing = any(not section['complete'] for section in sections)
        violation = any(section['complete'] and not section['conforms'] for section in sections)
        category = ('both' if missing and violation else 'coverage_only' if missing
                    else 'violation_only' if violation else 'neither')
        group['attempts'] += 1
        group[category] += 1
        group['all_sections'] += bool(row['all_sections'])
        group['arrived'] += bool(row['arrived'])
        group['tracking_pass'] += bool(row['tracking_pass'])
        if row['arrived'] and row['relative_arrival_time_error'] is not None:
            group['on_time_and_tracking'] += bool(
                row['tracking_pass'] and abs(row['relative_arrival_time_error']) <= .05)
        for index, section in enumerate(sections):
            group[f'section_{index}_observed_violation'] += bool(
                section['complete'] and not section['conforms'])
    return {f'{actor}:{cohort}': dict(counts) for (actor, cohort), counts in sorted(groups.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('analysis', type=Path)
    args = parser.parse_args()
    data = json.loads(args.analysis.read_text(encoding='utf-8-sig'))
    print(json.dumps(summarize(data['attempts']), indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
