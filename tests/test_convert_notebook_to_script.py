import json
import importlib.util
from pathlib import Path


MODULE_PATH = Path(__file__).parents[1] / 'convert_notebook_to_script.py'
SPEC = importlib.util.spec_from_file_location(
    'convert_notebook_to_script',
    MODULE_PATH,
)
convert_notebook_to_script = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(convert_notebook_to_script)


def test_export_keeps_multiline_import_block(tmp_path):
    notebook_path = tmp_path / 'example.ipynb'
    script_path = tmp_path / 'example.py'
    notebook = {
        'cells': [
            {
                'cell_type': 'code',
                'execution_count': None,
                'metadata': {},
                'outputs': [],
                'source': [
                    'print(\'before\')\n',
                    'from collections import (\n',
                    '    Counter,\n',
                    '    defaultdict,\n',
                    ')\n',
                    'print(\'after\')\n',
                ],
            },
        ],
        'metadata': {},
        'nbformat': 4,
        'nbformat_minor': 5,
    }
    notebook_path.write_text(json.dumps(notebook), encoding='utf8')

    convert_notebook_to_script.export(notebook_path, script_path)

    assert script_path.read_text(encoding='utf8') == (
        '# coding: utf-8\n'
        '\n'
        '\n'
        'from collections import (\n'
        '    Counter,\n'
        '    defaultdict,\n'
        ')\n'
        'print(\'before\')\n'
        'print(\'after\')\n'
    )


def test_export_adds_two_blank_lines_after_indented_block(tmp_path):
    notebook_path = tmp_path / 'example.ipynb'
    script_path = tmp_path / 'example.py'
    notebook = {
        'cells': [
            {
                'cell_type': 'code',
                'execution_count': None,
                'metadata': {},
                'outputs': [],
                'source': [
                    'class Perceptron:\n',
                    '\n',
                    '    def predict(self, X):\n',
                    '        return self.net_input(X)\n',
                    'v1 = np.array([1, 2, 3])\n',
                ],
            },
        ],
        'metadata': {},
        'nbformat': 4,
        'nbformat_minor': 5,
    }
    notebook_path.write_text(json.dumps(notebook), encoding='utf8')

    convert_notebook_to_script.export(notebook_path, script_path)

    assert script_path.read_text(encoding='utf8') == (
        '# coding: utf-8\n'
        '\n'
        '\n'
        'class Perceptron:\n'
        '\n'
        '    def predict(self, X):\n'
        '        return self.net_input(X)\n'
        '\n'
        '\n'
        'v1 = np.array([1, 2, 3])\n'
    )


def test_export_adds_two_blank_lines_before_top_level_def(tmp_path):
    notebook_path = tmp_path / 'example.ipynb'
    script_path = tmp_path / 'example.py'
    notebook = {
        'cells': [
            {
                'cell_type': 'code',
                'execution_count': None,
                'metadata': {},
                'outputs': [],
                'source': [
                    'value = 1\n',
                    'def add_one(value):\n',
                    '    return value + 1\n',
                ],
            },
        ],
        'metadata': {},
        'nbformat': 4,
        'nbformat_minor': 5,
    }
    notebook_path.write_text(json.dumps(notebook), encoding='utf8')

    convert_notebook_to_script.export(notebook_path, script_path)

    assert script_path.read_text(encoding='utf8') == (
        '# coding: utf-8\n'
        '\n'
        '\n'
        'value = 1\n'
        '\n'
        '\n'
        'def add_one(value):\n'
        '    return value + 1\n'
    )


def test_export_adds_two_blank_lines_between_import_and_def(tmp_path):
    notebook_path = tmp_path / 'example.ipynb'
    script_path = tmp_path / 'example.py'
    notebook = {
        'cells': [
            {
                'cell_type': 'code',
                'execution_count': None,
                'metadata': {},
                'outputs': [],
                'source': [
                    'import numpy as np\n',
                    'def as_array(values):\n',
                    '    return np.array(values)\n',
                ],
            },
        ],
        'metadata': {},
        'nbformat': 4,
        'nbformat_minor': 5,
    }
    notebook_path.write_text(json.dumps(notebook), encoding='utf8')

    convert_notebook_to_script.export(notebook_path, script_path)

    assert script_path.read_text(encoding='utf8') == (
        '# coding: utf-8\n'
        '\n'
        '\n'
        'import numpy as np\n'
        '\n'
        '\n'
        'def as_array(values):\n'
        '    return np.array(values)\n'
    )


def test_export_strips_ipython_magic_lines(tmp_path):
    notebook_path = tmp_path / 'example.ipynb'
    script_path = tmp_path / 'example.py'
    notebook = {
        'cells': [
            {
                'cell_type': 'code',
                'execution_count': None,
                'metadata': {},
                'outputs': [],
                'source': [
                    '%matplotlib inline\n',
                    'import numpy as np\n',
                    'values = np.array([1, 2, 3])\n',
                ],
            },
        ],
        'metadata': {},
        'nbformat': 4,
        'nbformat_minor': 5,
    }
    notebook_path.write_text(json.dumps(notebook), encoding='utf8')

    convert_notebook_to_script.export(notebook_path, script_path)

    assert script_path.read_text(encoding='utf8') == (
        '# coding: utf-8\n'
        '\n'
        '\n'
        'import numpy as np\n'
        'values = np.array([1, 2, 3])\n'
    )


def test_export_comments_out_active_plt_savefig_lines(tmp_path):
    notebook_path = tmp_path / 'example.ipynb'
    script_path = tmp_path / 'example.py'
    notebook = {
        'cells': [
            {
                'cell_type': 'code',
                'execution_count': None,
                'metadata': {},
                'outputs': [],
                'source': [
                    'plt.plot(values)\n',
                    'plt.savefig(\'figure.png\')\n',
                    '# plt.savefig(\'already-commented.png\')\n',
                    '    plt.savefig(\'indented.png\')\n',
                ],
            },
        ],
        'metadata': {},
        'nbformat': 4,
        'nbformat_minor': 5,
    }
    notebook_path.write_text(json.dumps(notebook), encoding='utf8')

    convert_notebook_to_script.export(notebook_path, script_path)

    assert script_path.read_text(encoding='utf8') == (
        '# coding: utf-8\n'
        '\n'
        '\n'
        'plt.plot(values)\n'
        '# plt.savefig(\'figure.png\')\n'
        '# plt.savefig(\'already-commented.png\')\n'
        '    # plt.savefig(\'indented.png\')\n'
    )


def test_export_comments_out_multiline_plt_savefig_block(tmp_path):
    notebook_path = tmp_path / 'example.ipynb'
    script_path = tmp_path / 'example.py'
    notebook = {
        'cells': [
            {
                'cell_type': 'code',
                'execution_count': None,
                'metadata': {},
                'outputs': [],
                'source': [
                    'plt.savefig(\'figure.png\', dpi=300,\n',
                    '            bbox_inches=\'tight\')\n',
                    'plt.show()\n',
                ],
            },
        ],
        'metadata': {},
        'nbformat': 4,
        'nbformat_minor': 5,
    }
    notebook_path.write_text(json.dumps(notebook), encoding='utf8')

    convert_notebook_to_script.export(notebook_path, script_path)

    assert script_path.read_text(encoding='utf8') == (
        '# coding: utf-8\n'
        '\n'
        '\n'
        '# plt.savefig(\'figure.png\', dpi=300,\n'
        '#             bbox_inches=\'tight\')\n'
        'plt.show()\n'
    )


def test_export_skips_shell_command_lines(tmp_path):
    notebook_path = tmp_path / 'example.ipynb'
    script_path = tmp_path / 'example.py'
    notebook = {
        'cells': [
            {
                'cell_type': 'code',
                'execution_count': None,
                'metadata': {},
                'outputs': [],
                'source': [
                    '#!uv add mlxtend\n',
                    '!uv add mlxtend\n',
                    'value = 1\n',
                ],
            },
        ],
        'metadata': {},
        'nbformat': 4,
        'nbformat_minor': 5,
    }
    notebook_path.write_text(json.dumps(notebook), encoding='utf8')

    convert_notebook_to_script.export(notebook_path, script_path)

    assert script_path.read_text(encoding='utf8') == (
        '# coding: utf-8\n'
        '\n'
        '\n'
        '#!uv add mlxtend\n'
        'value = 1\n'
    )


def test_export_inserts_markdown_section_titles(tmp_path):
    notebook_path = tmp_path / 'example.ipynb'
    script_path = tmp_path / 'example.py'
    notebook = {
        'cells': [
            {
                'cell_type': 'markdown',
                'metadata': {},
                'source': [
                    '# Loading the data\n',
                    'Regular paragraph text is ignored.\n',
                ],
            },
            {
                'cell_type': 'code',
                'execution_count': None,
                'metadata': {},
                'outputs': [],
                'source': [
                    'import numpy as np\n',
                    'values = np.array([1, 2, 3])\n',
                ],
            },
            {
                'cell_type': 'markdown',
                'metadata': {},
                'source': [
                    '## Plotting results\n',
                ],
            },
            {
                'cell_type': 'code',
                'execution_count': None,
                'metadata': {},
                'outputs': [],
                'source': [
                    'plt.plot(values)\n',
                ],
            },
        ],
        'metadata': {},
        'nbformat': 4,
        'nbformat_minor': 5,
    }
    notebook_path.write_text(json.dumps(notebook), encoding='utf8')

    convert_notebook_to_script.export(notebook_path, script_path)

    assert script_path.read_text(encoding='utf8') == (
        '# coding: utf-8\n'
        '\n'
        '\n'
        'import numpy as np\n'
        '\n'
        '\n'
        '# ============================================================\n'
        '# Loading the data\n'
        '# ============================================================\n'
        '\n'
        '\n'
        'values = np.array([1, 2, 3])\n'
        '\n'
        '\n'
        '# ============================================================\n'
        '# Plotting results\n'
        '# ============================================================\n'
        '\n'
        '\n'
        'plt.plot(values)\n'
    )


def test_export_skips_markdown_sections_without_code(tmp_path):
    notebook_path = tmp_path / 'example.ipynb'
    script_path = tmp_path / 'example.py'
    notebook = {
        'cells': [
            {
                'cell_type': 'markdown',
                'metadata': {},
                'source': [
                    '# Background\n',
                    'This section has prose only.\n',
                ],
            },
            {
                'cell_type': 'markdown',
                'metadata': {},
                'source': [
                    '## Model training\n',
                ],
            },
            {
                'cell_type': 'code',
                'execution_count': None,
                'metadata': {},
                'outputs': [],
                'source': [
                    'model.fit(X_train, y_train)\n',
                ],
            },
        ],
        'metadata': {},
        'nbformat': 4,
        'nbformat_minor': 5,
    }
    notebook_path.write_text(json.dumps(notebook), encoding='utf8')

    convert_notebook_to_script.export(notebook_path, script_path)

    assert script_path.read_text(encoding='utf8') == (
        '# coding: utf-8\n'
        '\n'
        '\n'
        '# ============================================================\n'
        '# Model training\n'
        '# ============================================================\n'
        '\n'
        '\n'
        'model.fit(X_train, y_train)\n'
    )


def test_export_skips_notebook_conversion_command(tmp_path):
    notebook_path = tmp_path / 'example.ipynb'
    script_path = tmp_path / 'example.py'
    notebook = {
        'cells': [
            {
                'cell_type': 'markdown',
                'metadata': {},
                'source': [
                    '# Summary\n',
                ],
            },
            {
                'cell_type': 'code',
                'execution_count': None,
                'metadata': {},
                'outputs': [],
                'source': [
                    'script = \'../.convert_notebook_to_script.py\'\n',
                    (
                        '! python {script} --input ch11.ipynb '
                        '--output ch11.py\n'
                    ),
                    '! python ../.convert_notebook_to_script.py \\\n',
                    '    --input ch02.ipynb \\\n',
                    '    --output ch02.py\n',
                ],
            },
        ],
        'metadata': {},
        'nbformat': 4,
        'nbformat_minor': 5,
    }
    notebook_path.write_text(json.dumps(notebook), encoding='utf8')

    convert_notebook_to_script.export(notebook_path, script_path)

    assert script_path.read_text(encoding='utf8') == (
        '# coding: utf-8\n'
        '\n'
        '\n'
    )
