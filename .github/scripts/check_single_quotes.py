#!/usr/bin/env python3
'''Verify Python source files and notebooks use single quotes.'''

from __future__ import annotations

import io
import json
import sys
import tokenize
from pathlib import Path

PROJECT_ROOT = Path('.').resolve()
NOTEBOOK_EXCLUDE_FILE = Path('temporary_ignore_notebook.txt')

EXCLUDED_DIRS = {
    '.git',
    '.hg',
    '.mypy_cache',
    '.pytest_cache',
    '.ruff_cache',
    '.svn',
    '.tox',
    '.venv',
    '.ipynb_checkpoints',
    '__pycache__',
    'build',
    'dist',
    'node_modules',
}

PREFIX_CHARS = {'r', 'u', 'f', 'b'}
SINGLE_QUOTE = '\''
DOUBLE_QUOTE = '\"'
TRIPLE_SINGLE = SINGLE_QUOTE * 3
TRIPLE_DOUBLE = DOUBLE_QUOTE * 3


def main():
    py_files = sorted(PROJECT_ROOT.rglob('*.py'))
    notebook_files = sorted(PROJECT_ROOT.rglob('*.ipynb'))
    notebook_excludes = read_exclude_file(NOTEBOOK_EXCLUDE_FILE)

    violations = []

    for path in py_files:
        if should_skip(path):
            continue
        violations.extend(check_python_file(path))

    for path in notebook_files:
        if should_skip(path) or matches_any(path, notebook_excludes):
            continue
        violations.extend(check_notebook(path))

    if violations:
        print(
            'Detected double-quoted string literals; '
            'please switch them to single quotes.'
        )
        for message in violations:
            print(message)
        return 1

    print('Single-quote check passed.')
    return 0


def should_skip(path):
    return any(part in EXCLUDED_DIRS for part in path.parts)


def read_exclude_file(path):
    if not path.exists():
        return []
    excludes = []
    for line in path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        excludes.append(line)
    return excludes


def matches_any(path, patterns):
    try:
        rel_path = path.resolve().relative_to(PROJECT_ROOT)
    except ValueError:
        rel_path = path
    rel_posix = rel_path.as_posix()
    return any(
        rel_path.match(pattern)
        or path.match(pattern)
        or rel_posix == pattern
        for pattern in patterns
    )


def check_python_file(path):
    try:
        source = path.read_text(encoding='utf-8')
    except UnicodeDecodeError:
        return [f'{path}: could not decode file using UTF-8']
    return list(check_source(source, path, context=None))


def check_notebook(path):
    try:
        notebook = json.loads(path.read_text(encoding='utf-8'))
    except UnicodeDecodeError:
        return [f'{path}: could not decode notebook using UTF-8']
    except json.JSONDecodeError as err:
        return [f'{path}: invalid JSON ({err})']

    violations = []
    cells = notebook.get('cells', [])

    for index, cell in enumerate(cells, start=1):
        if cell.get('cell_type') != 'code':
            continue
        source_lines = cell.get('source', [])
        if isinstance(source_lines, str):
            source_text = source_lines
        else:
            source_text = ''.join(source_lines)

        context = f'cell {index}'
        violations.extend(check_source(source_text, path, context=context))

    return violations


def check_source(source, path, context):
    reader = io.StringIO(source).readline
    try:
        tokens = tokenize.generate_tokens(reader)
    except tokenize.TokenError as err:
        yield f'{path}: failed to tokenize source ({err})'
        return

    for token in tokens:
        if token.type != tokenize.STRING:
            continue
        token_string = token.string
        quote = extract_quote(token_string)
        if quote is None:
            continue
        if quote == DOUBLE_QUOTE:
            line = token.start[0]
            column = token.start[1] + 1
            location = f'{path}'
            if context:
                location += f' ({context})'
            location += f':{line}:{column}'
            preview = shorten_string(token_string)
            yield f'{location}: uses double quote -> {preview}'


def extract_quote(token_string):
    index = 0
    length = len(token_string)
    while index < length and token_string[index].lower() in PREFIX_CHARS:
        index += 1
    if index >= length:
        return None
    if token_string[index:index + 3] in (TRIPLE_SINGLE, TRIPLE_DOUBLE):
        return token_string[index:index + 3]
    char = token_string[index]
    if char in (SINGLE_QUOTE, DOUBLE_QUOTE):
        return char
    return None


def shorten_string(token_string, limit=40):
    display = token_string
    if len(display) > limit:
        display = display[: limit - 3] + '...'
    return display


if __name__ == '__main__':
    sys.exit(main())
