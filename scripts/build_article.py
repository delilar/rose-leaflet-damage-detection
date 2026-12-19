"""Build canonical article.md with the exact upstream MISIS class and ГОСТ renderer.

Uses Mistune and XeLaTeX/Tectonic. Native author/abstract/classification commands
are filled without changing the class file. No models or notebooks are run and
no dependencies are installed globally. The TeX cache stays local to the project.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import argparse

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / 'build'
OUTPUT = ROOT / 'output'
TEX_TREE = Path('/usr/share/texlive/texmf-dist')


def run(args, *, env=None, input=None, capture=False):
    result = subprocess.run(args, cwd=ROOT, env=env, input=input, text=True,
                            encoding='utf-8', errors='replace', capture_output=True)
    if result.returncode:
        print(result.stdout[-7000:], file=sys.stderr)
        print(result.stderr[-3000:], file=sys.stderr)
        raise RuntimeError(f'Command failed ({result.returncode}): {args[0]}')
    return result.stdout


def run_logged(args, log_path, env):
    """Keep a live log during Tectonic's first-run bundle downloads."""
    with log_path.open('w', encoding='utf-8') as stream:
        process = subprocess.Popen(args, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True,
                                   encoding='utf-8', errors='replace')
        for line in process.stdout:
            stream.write(line)
            stream.flush()
        return_code = process.wait()
    text = log_path.read_text(encoding='utf-8')
    if return_code:
        print(text[-7000:], file=sys.stderr)
        raise RuntimeError(f'Command failed ({return_code}): {args[0]}')
    return text


def tex_environment():
    env = os.environ.copy()
    env['TECTONIC_CACHE_DIR'] = str(BUILD / 'tectonic-cache')
    if TEX_TREE.is_dir():
        # No system/global writes; bypass missing ls-R caches in this host image.
        env['TEXMF'] = f'{{{ROOT / "build/texmf-var"},/usr/share/texlive/texmf-dist,/usr/share/texmf,/etc/texmf}}'
        env['TEXINPUTS'] = f'.:{ROOT}//:/usr/share/texlive/texmf-dist/tex//:/usr/share/texmf/tex//:'
        env['TFMFONTS'] = '/usr/share/texlive/texmf-dist/fonts/tfm//:/usr/share/texmf/fonts/tfm//:'
        env['VFFONTS'] = '/usr/share/texlive/texmf-dist/fonts/vf//:'
        env['TEXMFVAR'] = str(BUILD / 'texmf-var')
        env['TEXMFCONFIG'] = str(BUILD / 'texmf-config')
        fmt = BUILD / 'texmf-var/web2c/xetex'
        fmt.mkdir(parents=True, exist_ok=True)
        env['TEXFORMATS'] = str(fmt) + ':'
        if not (fmt / 'xelatex.fmt').is_file():
            log = run(['xetex', '-ini', '-etex', '-jobname=xelatex',
                       '-output-directory=' + str(fmt), '-interaction=nonstopmode',
                       str(TEX_TREE / 'tex/latex/tex-ini-files/xelatex.ini')], env=env)
            (BUILD / 'format-build.stdout').write_text(log)
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', choices=('auto', 'xelatex', 'tectonic'), default='auto')
    parser.add_argument('--converter', choices=('auto', 'pandoc', 'mistune'), default='auto')
    parser.add_argument('--prepare-only', action='store_true', help='Generate LaTeX but do not compile a PDF')
    args = parser.parse_args()
    BUILD.mkdir(exist_ok=True)
    OUTPUT.mkdir(exist_ok=True)
    article = ROOT / 'article.md'
    if not article.is_file():
        raise SystemExit('Canonical article.md is not available yet.')
    source_bytes = article.read_bytes()
    source = source_bytes.decode('utf-8-sig').replace('\r\n','\n')
    captured_source_sha256 = hashlib.sha256(source_bytes).hexdigest()
    title_match = re.search(r'^#\s+(.+)$', source, re.M)
    if not title_match:
        raise SystemExit('article.md must contain a level-1 title.')
    title = title_match.group(1)
    # Promote metadata to the ORIGINAL class's native title, author and abstract
    # commands. Unconfirmed affiliation/contact fields stay empty by user request.
    abstract = re.search(r'## Аннотация\s*\n\n([\s\S]*?)\n\n\*\*Ключевые слова:\*\*\s*(.+)', source)
    if not abstract: raise ValueError('Missing canonical abstract/keywords')
    abstract_text, keyword_text = abstract.groups()
    body_source = source[source.index('## Введение'):]
    body_source = re.sub(r'\*\*Authors and affiliations:\*\*[^\n]*\n', '', body_source)
    (BUILD / 'article_body.md').write_text(body_source, encoding='utf-8')
    bibliography = [ROOT / 'references.bib']
    revision_bib = ROOT / 'references_revision.bib'
    if revision_bib.is_file():
        bibliography.append(revision_bib)
    teacher_bib = ROOT / 'references_teacher_20261215.bib'
    if teacher_bib.is_file(): bibliography.append(teacher_bib)
    pandoc = os.environ.get('PANDOC') or shutil.which('pandoc')
    if args.converter == 'pandoc':
        raise SystemExit('The teacher revision uses the verified Mistune/ГОСТ renderer; pass --converter mistune.')
    use_pandoc = False
    if use_pandoc:
        if not pandoc:
            raise SystemExit('Pandoc was explicitly requested but is unavailable.')
        bib_args = ['--bibliography=' + str(path) for path in bibliography]
        body = run([pandoc, str(BUILD / 'article_body.md'), '--from=markdown',
                    '--to=latex', '--citeproc', *bib_args,
                    '--csl=scripts/draft-numeric.csl', '--lua-filter=scripts/article-layout.lua',
                    '--metadata=reference-section-title:Литература', '--wrap=none'])
        conversion_report = {'converter': run([pandoc, '--version']).splitlines()[0]}
    else:
        try:
            from markdown_latex_fallback import convert
        except ImportError as exc:
            raise SystemExit('Use Python with Mistune installed, or provide Pandoc; no global packages are installed.') from exc
        body, conversion_report = convert(body_source, ROOT, bibliography)
    conversion_report['bibliography'] = [path.name for path in bibliography]
    (BUILD / 'conversion_report.json').write_text(json.dumps(conversion_report, ensure_ascii=False, indent=2), encoding='utf-8')
    # CSL references require the standard definitions supplied by Pandoc templates.
    wrapper = r'''% Generated from article.md. Edit article.md, not this file.
% Preliminary manuscript; original data have known split leakage.
\documentclass{misisarticle}
\usepackage{fancyhdr}
\usepackage{float}
\usepackage{bookmark}
\usepackage{placeins}
\raggedbottom
\addto\captionsrussian{\renewcommand{\refname}{ЛИТЕРАТУРА}}
\providecommand{\tightlist}{\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}
\pagestyle{fancy}\fancyhf{}
\fancyfoot[L]{\scriptsize Рабочая версия — реквизиты авторов не заполнены}
\fancyfoot[R]{\scriptsize\thepage}
\renewcommand{\headrulewidth}{0pt}\renewcommand{\footrulewidth}{0.2pt}
\setlength{\footskip}{20pt}
% PROMPT has contradictory table-number rules. Its final verdict explicitly
% requires Arabic numbers. The upstream class file itself remains unchanged.
\renewcommand{\thetable}{\arabic{table}}
\grnti{28.23.15}
\asjc{1707}
\oecd{1.2}
\title{__TITLE__}
\misisauthor{Хахалев Леонид Сергеевич}{}{}{}
\misisauthor{Мороз Артем Сергеевич}{}{}{}
\setabstract{__ABSTRACT__}
\setkeywords{__KEYWORDS__}
\begin{document}
\maketitle\thispagestyle{fancy}
__BODY__
\end{document}
'''
    if use_pandoc:
        title_tex = run([pandoc,'-f','markdown','-t','latex','--wrap=none'], input=title).strip()
    else:
        from markdown_latex_fallback import escape
        title_tex = escape(title)
    if use_pandoc:
        raise ValueError('Teacher template build requires the verified Mistune/ГОСТ renderer; pass --converter mistune')
    from markdown_latex_fallback import Renderer
    metadata_renderer = Renderer(ROOT,bibliography)
    generated = (wrapper.replace('__TITLE__',title_tex)
        .replace('__ABSTRACT__',metadata_renderer.text(abstract_text))
        .replace('__KEYWORDS__',metadata_renderer.text(keyword_text))
        .replace('__BODY__',body.replace(r'\begin{thebibliography}',r'\FloatBarrier'+'\n'+r'\begin{thebibliography}')))
    (ROOT / 'article.tex').write_text(generated, encoding='utf-8')
    if args.prepare_only:
        print('Prepared article.tex; PDF compilation was not requested.')
        return
    env = tex_environment()
    xelatex = os.environ.get('XELATEX') or shutil.which('xelatex')
    tectonic = os.environ.get('TECTONIC') or shutil.which('tectonic')
    engine = args.engine if args.engine != 'auto' else ('xelatex' if xelatex else 'tectonic')
    if engine == 'xelatex':
        if not xelatex:
            raise SystemExit('XeLaTeX was explicitly requested but is unavailable.')
        for pass_index in (1,2):
            stdout = run([xelatex, '-interaction=nonstopmode', '-halt-on-error',
                          '-file-line-error', '-output-directory=build', 'article.tex'],env=env)
            (BUILD / f'xelatex-pass-{pass_index}.stdout').write_text(stdout, encoding='utf-8')
        engine_version = run([xelatex, '--version']).splitlines()[0]
    else:
        if not tectonic:
            raise SystemExit('Neither XeLaTeX nor Tectonic is available; generated article.tex is retained.')
        stdout = run_logged([tectonic, '--keep-logs', '--keep-intermediates', '--print',
                             '--reruns', '1', '--outdir', str(BUILD), 'article.tex'],
                            BUILD / 'tectonic.stdout', env)
        engine_version = run([tectonic, '--version']).splitlines()[0]
    pdf = BUILD / 'article.pdf'
    if hashlib.sha256(article.read_bytes()).hexdigest() != captured_source_sha256:
        raise RuntimeError('article.md changed during compilation; rerun the build before publishing the generated PDF.')
    shutil.copyfile(pdf, OUTPUT / 'article_draft.pdf')
    manifest={
        'status':'working draft, not ready for journal submission',
        'source':'article.md',
        'source_sha256':captured_source_sha256,
        'pdf':'output/article_draft.pdf',
        'pdf_sha256':hashlib.sha256(pdf.read_bytes()).hexdigest(),
        'converter': conversion_report,
        'tex_engine': engine_version,
        'bibliography_sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in bibliography},
        'no_training_or_inference':True,
        'class_sha256':hashlib.sha256((ROOT/'misisarticle.cls').read_bytes()).hexdigest(),
        'tex_sha256':hashlib.sha256((ROOT/'article.tex').read_bytes()).hexdigest(),
        'figure_sha256':{m:hashlib.sha256((ROOT/m).read_bytes()).hexdigest() for m in re.findall(r'!\[[^\n]*\]\(([^)]+)\)',source)},
        'build_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'renderer_sha256':hashlib.sha256((ROOT/'scripts/markdown_latex_fallback.py').read_bytes()).hexdigest(),
    }
    (BUILD / 'build_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Built {OUTPUT / "article_draft.pdf"}')


if __name__ == '__main__':
    main()
