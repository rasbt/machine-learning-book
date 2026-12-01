#!/usr/bin/env python3
'''
Fail if any Jupyter *code cell* line exceeds a maximum length.
- Ignores outputs entirely
- Checks only cells with cell_type == 'code'

Usage examples:
  python scripts/check_notebook_line_length.py
  python scripts/check_notebook_line_length.py --max-len 76
  python scripts/check_notebook_line_length.py \
    --exclude '.ipynb_checkpoints/*' \
    'notebooks/**/*.ipynb'
'''

import argparse
import sys
from pathlib import Path

import nbformat as nbf

DEFAULT_EXCLUDE_FILE = Path('temporary_ignore_notebook.txt')


def parse_args():
    p = argparse.ArgumentParser(
        description='Check code-cell line lengths in .ipynb files.'
    )
    p.add_argument(
        '--max-len',
        type=int,
        default=76,
        help='Maximum allowed characters per line (default: 76)',
    )
    p.add_argument(
        '--exclude',
        action='append',
        default=[],
        help=(
            'Glob pattern(s) to exclude (repeatable). Example: '
            '--exclude ".ipynb_checkpoints/*"'
        ),
    )
    p.add_argument(
        '--exclude-file',
        action='append',
        default=[str(DEFAULT_EXCLUDE_FILE)],
        help='File with one exclude glob per line.',
    )
    p.add_argument(
        'patterns',
        nargs='*',
        default=['**/*.ipynb'],
        help=(
            'Glob pattern(s) of notebooks to check '
            '(default: "**/*.ipynb").'
        ),
    )
    return p.parse_args()


def read_exclude_files(paths):
    excludes = []
    for path in paths:
        exclude_path = Path(path)
        if not exclude_path.exists():
            continue
        for line in exclude_path.read_text(encoding='utf-8').splitlines():
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            excludes.append(line)
    return excludes


def is_excluded(path: Path, exclude_globs) -> bool:
    project_root = Path('.').resolve()
    try:
        rel_path = path.resolve().relative_to(project_root)
    except ValueError:
        rel_path = path
    rel_posix = rel_path.as_posix()
    return any(
        rel_path.match(glob) or path.match(glob) or rel_posix == glob
        for glob in exclude_globs
    )


def main():
    args = parse_args()
    exclude_globs = args.exclude + read_exclude_files(args.exclude_file)

    # Expand all patterns (recursive)
    nb_paths = []
    for pat in args.patterns:
        nb_paths.extend(Path('.').glob(pat))
    # De-duplicate and filter exclusions
    nb_paths = sorted({
        p.resolve() for p in nb_paths if p.suffix == '.ipynb'
    })
    nb_paths = [p for p in nb_paths if not is_excluded(p, exclude_globs)]

    if not nb_paths:
        print('No notebooks found to check.')
        return 0

    violations = []

    for nb_path in nb_paths:
        try:
            nb = nbf.read(nb_path, as_version=4)
        except Exception as e:
            # Warn but do not fail the job due to one unreadable file.
            print(f'::warning file={nb_path}::Failed to read notebook: {e}')
            continue

        for ci, cell in enumerate(nb.cells, start=1):
            if cell.get('cell_type') != 'code':
                continue

            src = cell.get('source', '')
            # 'source' may be str or list[str]
            lines = src if isinstance(src, list) else src.splitlines()

            for li, line in enumerate(lines, start=1):
                length = len(line)
                if length > args.max_len:
                    # GitHub annotations cannot point inside notebooks.
                    print(
                        f'::error file={nb_path}::Line length {length} '
                        f'exceeds '
                        f'{args.max_len} in code cell {ci}, line {li}'
                    )
                    # Keep a short snippet for the summary
                    if len(line) <= 120:
                        snippet = line
                    else:
                        snippet = line[:120] + '...'
                    violations.append(
                        (str(nb_path), ci, li, length, snippet)
                    )

    if violations:
        print('\nFound lines exceeding the limit:\n')
        for path, ci, li, length, snippet in violations:
            print(
                f'- {path} | cell {ci} line {li}: {length} chars\n'
                f'    {snippet}'
            )
        return 1

    print(
        f'All notebooks pass: no code-cell lines exceed '
        f'{args.max_len} characters.'
    )
    return 0


if __name__ == '__main__':
    sys.exit(main())
