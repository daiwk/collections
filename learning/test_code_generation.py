"""Run the real generators/entrypoint in disposable copies, never publish.

Pandoc/XeLaTeX, Graphviz, print_dives' optional PDF runtime and Git writes are
explicit boundary doubles here. HTML/Node generation and PDF Markdown are real;
the PDF-shaped fixture files are not claimed as rendered PDFs.
"""
import ast
from hashlib import sha256
from html import escape
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

import link_code

ROOT = Path(__file__).resolve().parents[1]
DRIVER = r'''
import json, os
from pathlib import Path
import subprocess, sys
name, args = Path(sys.argv[0]).name, sys.argv[1:]
with open(os.environ['CALL_LOG'], 'a') as log:
    log.write(json.dumps([name, *args]) + '\n')
repo = Path(os.environ['FIXTURE_REPO'])
if name == 'python-build':
    if args[0] == 'learning/print_dives.py':
        Path(args[1]).write_bytes(b'%PDF-boundary-double\n')
    elif args[0] == 'gen_dot_sub.py':
        pass
    elif args[0].startswith('./posts/change_format_'):
        sys.stdout.write(sys.stdin.read())
    else:
        sys.exit(subprocess.call([os.environ['REAL_PYTHON'], *args]))
elif name == 'pandoc':
    guide = (repo/'learning/llm-interview/practice/interview.html').read_text()
    assert guide.count('data-code-counterpart') == 1, 'navigation must precede PDF/packaging'
    if os.environ.get('FAIL_PANDOC') == '1':
        sys.exit(47)
    source = next((Path(arg) for arg in args if arg.endswith('learning.md')), None)
    if source is not None:
        text = source.read_text()
        assert text.count('https://daiwk.github.io/coding-practice/docs/SOCIAL_INTERVIEW.md.html#') == 25
        Path(os.environ['PDF_INPUT_CAPTURE']).write_text(text)
    Path(args[args.index('-o')+1]).write_bytes(b'%PDF-boundary-double\n')
elif name == 'git':
    if args[0] in ('add', 'commit', 'push'):
        assert (repo/'learning/llm-interview/practice/interview.html').read_text().count('data-code-counterpart') == 1
        # Record the original staging/commit/push contract, but perform no Git writes.
    else:
        sys.exit(subprocess.call([os.environ['REAL_GIT'], *args]))
elif name != 'xelatex':
    raise ValueError(name)
'''


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='learning-generation-')
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.repo = self.base / 'independent checkout'
        self.repo.mkdir()
        for name in ('gen_learning.py', 'gen_pdfs.sh', 'route_schematics.py'):
            shutil.copyfile(ROOT / name, self.repo / name)
        shutil.copytree(ROOT / 'learning', self.repo / 'learning',
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        posts = self.repo / 'posts'
        posts.mkdir()
        (posts / 'SUMMARY.md').write_text('* [6.llm\\_math](6.llm_math.md)\n')
        shell = (self.repo / 'gen_pdfs.sh').read_text()
        for name in set(re.findall(r'^\s+change_format ([\w-]+) ', shell, re.M)):
            (posts / (name + '.md.raw')).write_text('# Preserved source fixture\n')
        (self.repo / 'unrelated.txt').write_text('unrelated staged work\n')
        self.env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1',
                        REAL_PYTHON=sys.executable, REAL_GIT=shutil.which('git'),
                        GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM='1',
                        CALL_LOG=str(self.base / 'calls.jsonl'),
                        FIXTURE_REPO=str(self.repo),
                        PDF_INPUT_CAPTURE=str(self.base / 'interview-pdf-input.md'),
                        PDF_OUTPUT_DIR=str(self.base / 'pdf output'))
        for variable in ('LEARNING_ONLY', 'SKIP_GIT', 'FAIL_PANDOC', 'GIT_DIR',
                         'GIT_WORK_TREE', 'GIT_INDEX_FILE', 'GIT_COMMON_DIR',
                         'GIT_CONFIG_PARAMETERS', 'GIT_CONFIG_COUNT'):
            self.env.pop(variable, None)
        self.run_command([self.env['REAL_GIT'], 'init', '-q'])
        self.run_command([self.env['REAL_GIT'], 'add', 'posts/llm_note.md.raw', 'unrelated.txt'])
        self.run_command([self.env['REAL_GIT'], '-c', 'user.name=Test', '-c',
                          'user.email=test@example.invalid', 'commit', '-qm', 'Fixture baseline'])
        tools = self.base / 'boundary doubles'
        tools.mkdir()
        for name in ('python-build', 'pandoc', 'xelatex', 'git'):
            tool = tools / name
            tool.write_text('#!' + sys.executable + '\n' + DRIVER)
            tool.chmod(0o755)
        self.env.update(PATH=str(tools) + os.pathsep + self.env['PATH'], PYTHON=str(tools / 'python-build'))

    def run_command(self, argv, *, cwd=None, expected=0, extra=None):
        result = subprocess.run(argv, cwd=cwd or self.repo, env=dict(self.env, **(extra or {})),
                                text=True, capture_output=True, timeout=180)
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        return result

    def entrypoint(self, **extra):
        # Invoke from outside the repository: retain the original script's cd semantics.
        return self.run_command(['bash', str(self.repo / 'gen_pdfs.sh')], cwd=self.base, extra=extra)

    def files(self):
        return {str(p.relative_to(self.repo)): sha256(p.read_bytes()).hexdigest()
                for folder in ('learning', 'posts') for p in (self.repo / folder).rglob('*') if p.is_file()}

    def calls(self):
        return [json.loads(line) for line in (self.base / 'calls.jsonl').read_text().splitlines()]

    def damage_generated_navigation(self):
        site = self.repo / 'learning/llm-interview'
        for name in ('_assets/lesson.js', '_assets/deep-dives/study.js'):
            file = site / name
            file.write_text(file.read_text().split('\n' + link_code.MARKER)[0].rstrip() + '\n')
        guide = site / 'practice/interview.html'
        guide.write_text(re.sub(r'\n<script defer src="../_assets/code-links.js[^\n]+</script>', '', guide.read_text()))

    def test_original_learning_command_repairs_regeneration_and_is_idempotent(self):
        self.env.pop('PYTHONDONTWRITEBYTECODE', None)
        self.damage_generated_navigation()
        self.entrypoint(LEARNING_ONLY='1', SKIP_GIT='1')
        first = self.files()
        self.entrypoint(LEARNING_ONLY='1', SKIP_GIT='1')
        self.assertEqual(self.files(), first)
        self.assertFalse(list(self.repo.rglob('__pycache__')))
        # Standalone test modules are separate commands, not part of gen_pdfs.sh.
        self.env['PYTHONDONTWRITEBYTECODE'] = '1'
        self.run_command([sys.executable, 'learning/link_code.py', '--check'])
        self.run_command([sys.executable, 'learning/test_code_links.py'])
        self.run_command(['node', 'learning/render_dives.js', '--check'])
        self.run_command(['node', 'learning/test_code_links.cjs'])
        self.assertEqual(sorted(p.name for p in (self.base / 'pdf output').iterdir()),
                         ['deep-dives.pdf', 'learning.pdf'])
        self.assertFalse(any(row[0] == 'git' and row[1] in ('add', 'commit', 'push') for row in self.calls()))
        self.assertFalse(list(self.repo.glob('.pdf-build.*')))
        self.assertFalse(list(self.repo.rglob('__pycache__')))

    def test_direct_html_generation_also_restores_deleted_outputs(self):
        self.env.pop('PYTHONDONTWRITEBYTECODE', None)
        self.damage_generated_navigation()
        (self.repo / 'learning/llm-interview/practice/interview.html').unlink()
        (self.repo / 'learning/llm-interview/algorithm/01-transformer/causal-attention.html').unlink()
        command = [sys.executable, str(self.repo / 'gen_learning.py'),
                   '--interview-pdf-input', str(self.base / 'direct-pdf-input.md')]
        self.run_command(command, cwd=self.base)
        first = self.files()
        self.run_command(command, cwd=self.base)
        self.assertEqual(self.files(), first)
        self.run_command([sys.executable, 'learning/link_code.py', '--check'])
        self.assertEqual((self.base / 'direct-pdf-input.md').read_text().count(
            'https://daiwk.github.io/coding-practice/docs/SOCIAL_INTERVIEW.md.html#'), 25)
        self.assertFalse(list(self.repo.rglob('__pycache__')))

    def test_full_entrypoint_preserves_git_contract_without_executing_writes(self):
        self.env.pop('PYTHONDONTWRITEBYTECODE', None)
        self.entrypoint(COMMIT_MESSAGE='Original full build contract')
        calls = self.calls()
        self.assertIn(['python-build', 'gen_dot_sub.py'], calls)
        self.assertFalse(any(row[:2] == ['python-build', 'learning/print_dives.py'] for row in calls))
        self.assertEqual(sum(row[:2] == ['python-build', './posts/change_format_pdf.py'] for row in calls), 18)
        self.assertEqual(sum(row[:2] == ['python-build', './posts/change_format_md.py'] for row in calls), 18)
        self.assertIn(['git', 'commit', '-m', 'Original full build contract'], calls)
        self.assertEqual(calls[-1], ['git', 'push'])
        self.assertIn('posts', next(row for row in calls if row[:2] == ['git', 'add']))
        self.assertFalse(list(self.repo.rglob('__pycache__')))

    def test_scoped_note_and_unrelated_staging_are_preserved(self):
        note = self.repo / 'posts/llm_note.md.raw'
        note.write_text(note.read_text() + 'Author edit\n')
        (self.repo / 'unrelated.txt').write_text('Unrelated staged edit\n')
        self.run_command([self.env['REAL_GIT'], 'add', 'posts/llm_note.md.raw', 'unrelated.txt'])
        note.write_text(note.read_text() + 'Unstaged edit\n')
        self.entrypoint(LEARNING_ONLY='1', COMMIT_MESSAGE='Scoped build')
        calls = self.calls()
        staged = next(row for row in calls if row[:2] == ['git', 'add'])
        self.assertIn('posts/llm_note.md.raw', staged)
        self.assertIn('posts/4.llm_note.md', staged)
        commit = next(row for row in calls if row[:2] == ['git', 'commit'])
        self.assertIn('--only', commit)
        self.assertNotIn('unrelated.txt', commit)
        self.assertEqual(calls[-1], ['git', 'push'])
        self.assertEqual((self.repo / 'posts/4.llm_note.md').read_text(), note.read_text())

    def test_invalid_mapping_stops_before_pdf_and_git_writes(self):
        file = self.repo / 'learning/llm-interview/_source/code-links.json'
        data = json.loads(file.read_text())
        data['questions'][1] = data['questions'][0]
        file.write_text(json.dumps(data))
        self.run_command(['bash', str(self.repo / 'gen_pdfs.sh')], cwd=self.base, expected=1,
                         extra={'LEARNING_ONLY': '1'})
        self.assertFalse(any(row[0] == 'pandoc' or row[0] == 'git' and row[1] in ('add', 'commit', 'push')
                             for row in self.calls()))

    def test_pdf_failure_stops_before_staging_and_cleans_build_directory(self):
        self.run_command(['bash', str(self.repo / 'gen_pdfs.sh')], cwd=self.base, expected=47,
                         extra={'LEARNING_ONLY': '1', 'FAIL_PANDOC': '1'})
        self.assertFalse(any(row[0] == 'git' and row[1] in ('add', 'commit', 'push') for row in self.calls()))
        self.assertFalse(list(self.repo.glob('.pdf-build.*')))

    def test_full_build_rejects_unrelated_staging_before_generation(self):
        (self.repo / 'unrelated.txt').write_text('Unrelated staged edit\n')
        self.run_command([self.env['REAL_GIT'], 'add', 'unrelated.txt'])
        self.run_command(['bash', str(self.repo / 'gen_pdfs.sh')], cwd=self.base, expected=1)
        self.assertFalse(any(row[0] in ('python-build', 'pandoc') for row in self.calls()))

    def test_print_manuscript_has_real_links_but_no_reading_placeholder(self):
        # Exercise the real pure manuscript function without requiring optional PDF packages.
        module = ast.parse((self.repo / 'learning/print_dives.py').read_text())
        function = next(n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == 'manuscript')
        site = self.repo / 'learning/llm-interview'
        namespace = dict(ROOT=site, ASSETS=site / '_assets/deep-dives', PUBLIC='https://example.invalid/',
                         escape=escape, source_url=link_code.source_url)
        exec(compile(ast.Module(body=[function], type_ignores=[]), '<manuscript>', 'exec'), namespace)
        entries = json.loads((site / '_source/deep-dives.json').read_text())
        manuscript = namespace['manuscript'](entries, 'test')
        self.assertEqual(manuscript.count('class="code-counterpart"'), 23)
        self.assertNotIn('topics/technical-decisions-collaboration/', manuscript)
        self.assertIn('topics/transformer-attention/', manuscript)


if __name__ == '__main__':
    unittest.main(verbosity=2)
