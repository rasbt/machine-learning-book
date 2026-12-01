#!/usr/bin/env python
"""Convert a Jupyter notebook to a cleaned Python script."""

import argparse
import json


SKIP_LINE_PREFIXES = (
    'Image(filename=',
    '# In[',
    '# <hr>',
    'from IPython.display import Image',
    'get_ipython()',
    '# <br>',
)

SECTION_SEPARATOR = '# ' + '=' * 60 + '\n'


def _source_lines(source):
    if isinstance(source, list):
        lines = source
    else:
        lines = source.splitlines(keepends=True)

    for line in lines:
        if line.endswith('\n'):
            yield line
        else:
            yield f'{line}\n'


def _is_import_start(line):
    stripped = line.lstrip()
    return stripped.startswith('import ') or (
        stripped.startswith('from ') and ' import ' in stripped
    )


def _should_skip_line(line):
    return (
        line.startswith(SKIP_LINE_PREFIXES)
        or line.lstrip().startswith('%')
    )


def _is_shell_command(line):
    return line.lstrip().startswith('!')


def _is_conversion_script_assignment(line):
    stripped = line.strip()
    return (
        stripped.startswith('script = ')
        and 'convert_notebook_to_script.py' in stripped
    )


def _skip_continued_command(lines, index):
    index += 1

    while index < len(lines) and lines[index - 1].rstrip().endswith('\\'):
        index += 1

    return index


def _is_plt_savefig_start(line):
    return line.lstrip(' ').startswith('plt.savefig(')


def _comment_out_plt_savefig(line):
    stripped = line.lstrip(' ')
    indent = line[:len(line) - len(stripped)]

    if _is_plt_savefig_start(line):
        return f'{indent}# {stripped}'

    return line


def _comment_out_line(line):
    return f'# {line}'


def _read_plt_savefig_block(lines, start):
    block = [lines[start]]
    balance = _paren_balance(lines[start])
    index = start + 1

    while balance > 0 and index < len(lines):
        block.append(lines[index])
        balance += _paren_balance(lines[index])
        index += 1

    return block, index


def _comment_out_plt_savefig_block(block):
    commented = [_comment_out_plt_savefig(block[0])]
    for line in block[1:]:
        commented.append(_comment_out_line(line))
    return commented


def _markdown_title(line):
    stripped = line.strip()
    hashes = len(stripped) - len(stripped.lstrip('#'))

    if hashes == 0:
        return None

    title = stripped[hashes:].strip()
    if not title:
        return None

    return title


def _section_title_lines(title):
    return [
        SECTION_SEPARATOR,
        f'# {title}\n',
        SECTION_SEPARATOR,
    ]


def _has_content(lines):
    return any(line.strip() for line in lines)


def _append_section_title(lines, title, has_prior_output):
    if has_prior_output:
        lines.extend(['\n', '\n'])

    lines.extend(_section_title_lines(title))
    lines.extend(['\n', '\n'])


def _paren_balance(line):
    return line.count('(') - line.count(')')


def _read_import_block(lines, start):
    block = [lines[start]]
    balance = _paren_balance(lines[start])
    index = start + 1

    while balance > 0 and index < len(lines):
        block.append(lines[index])
        balance += _paren_balance(lines[index])
        index += 1

    return block, index


def _import_key(block):
    return ''.join(line.strip() for line in block)


def _indent_level(line):
    return len(line) - len(line.lstrip(' '))


def _is_closing_delimiter(line):
    return line.lstrip().startswith((')', ']', '}'))


def _is_top_level_def(line):
    return line.startswith('def ')


def _ensure_blank_lines(lines, count):
    existing = 0

    for line in reversed(lines):
        if line.strip():
            break
        existing += 1

    missing = count - existing
    if missing > 0:
        lines.extend(['\n'] * missing)


def _add_blank_lines_after_blocks(lines):
    formatted_lines = []
    previous_indent = 0

    for line in lines:
        stripped = line.strip()
        current_indent = _indent_level(line)

        if (
            stripped
            and current_indent == 0
            and previous_indent > 0
            and formatted_lines
            and formatted_lines[-1].strip()
            and not _is_closing_delimiter(line)
        ):
            _ensure_blank_lines(formatted_lines, 2)

        if (
            stripped
            and _is_top_level_def(line)
            and _has_content(formatted_lines)
        ):
            _ensure_blank_lines(formatted_lines, 2)

        formatted_lines.append(line)

        if stripped:
            previous_indent = current_indent

    return formatted_lines


def _collect_lines(cells):
    imports = []
    existing_imports = set()
    clean_content = []
    pending_title = None

    for cell in cells:
        if cell.get('cell_type') == 'markdown':
            for line in _source_lines(cell.get('source', '')):
                title = _markdown_title(line)
                if title:
                    pending_title = title
            continue

        if cell.get('cell_type') != 'code':
            continue

        lines = list(_source_lines(cell.get('source', '')))
        index = 0

        while index < len(lines):
            line = lines[index].rstrip(' ')

            if _should_skip_line(line):
                index += 1
                continue

            if _is_conversion_script_assignment(line):
                index += 1
                continue

            if _is_shell_command(line):
                index = _skip_continued_command(lines, index)
                continue

            if _is_import_start(line):
                block, index = _read_import_block(lines, index)
                block = [block_line.rstrip(' ') for block_line in block]
                key = _import_key(block)

                if key not in existing_imports:
                    imports.extend(block)
                    existing_imports.add(key)
                continue

            if _is_plt_savefig_start(line):
                block, index = _read_plt_savefig_block(lines, index)
                for line in _comment_out_plt_savefig_block(block):
                    if pending_title and line.strip():
                        has_prior_output = (
                            bool(imports) or _has_content(clean_content)
                        )
                        _append_section_title(
                            clean_content,
                            pending_title,
                            has_prior_output,
                        )
                        pending_title = None
                    clean_content.append(line)
                continue

            if pending_title and line.strip():
                has_prior_output = (
                    bool(imports) or _has_content(clean_content)
                )
                _append_section_title(
                    clean_content,
                    pending_title,
                    has_prior_output,
                )
                pending_title = None

            if line.strip() or not pending_title:
                clean_content.append(line)

            index += 1

    return imports, _add_blank_lines_after_blocks(clean_content)


def export(input_path, output_path):
    with open(input_path, 'r', encoding='utf8') as f:
        notebook = json.load(f)

    imports, clean_content = _collect_lines(notebook['cells'])
    output_lines = ['# coding: utf-8\n\n\n'] + imports
    first_content = next(
        (line for line in clean_content if line.strip()),
        None,
    )

    if first_content and _is_top_level_def(first_content):
        _ensure_blank_lines(output_lines, 2)

    output_lines.extend(clean_content)

    with open(output_path, 'w', encoding='utf8') as f:
        f.writelines(output_lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Convert Jupyter notebook to Python script.'
    )
    parser.add_argument(
        '-i',
        '--input',
        required=True,
        help='Path to the Jupyter Notebook file',
    )
    parser.add_argument(
        '-o',
        '--output',
        required=True,
        help='Path to the Python script file',
    )
    parser.add_argument(
        '-v',
        '--version',
        action='version',
        version='v. 0.1',
    )
    args = parser.parse_args(argv)

    export(args.input, args.output)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
