"""Narrow Markdown-to-LaTeX fallback for this manuscript when Pandoc is absent.

Uses Mistune AST, numeric first-citation references from the supplied BibTeX files,
and preserves math verbatim. Bibliography follows the teacher's ГОСТ field order.
Unsupported Markdown nodes fail explicitly instead of silently dropping content.
"""
from __future__ import annotations
import json
from pathlib import Path
import re
import mistune


def escape(text):
    mapping = {'\\': r'\textbackslash{}', '{': r'\{', '}': r'\}', '$': r'\$',
               '&': r'\&', '#': r'\#', '%': r'\%', '_': r'\_',
               '^': r'\textasciicircum{}', '~': r'\textasciitilde{}'}
    return ''.join(mapping.get(ch, ch) for ch in text)


def bibtex_entries(paths):
    result = {}
    for path in paths:
        text = path.read_text(encoding='utf-8-sig')
        for match in re.finditer(r'@(\w+)\s*\{\s*([^,\s]+)\s*,', text):
            kind, key = match.groups()
            if kind.lower() in ('comment', 'preamble', 'string'):
                continue
            pos = match.end(); fields = {}
            while pos < len(text):
                while pos < len(text) and (text[pos].isspace() or text[pos] == ','):
                    pos += 1
                if pos >= len(text) or text[pos] == '}':
                    break
                field = re.match(r'(\w+)\s*=\s*', text[pos:])
                if not field:
                    raise ValueError(f'Unsupported BibTeX syntax near {key}')
                name = field.group(1).lower(); pos += field.end()
                if text[pos] == '{':
                    pos += 1; start = pos; depth = 1
                    while pos < len(text) and depth:
                        if text[pos] == '{' and (pos == 0 or text[pos-1] != '\\'): depth += 1
                        elif text[pos] == '}' and (pos == 0 or text[pos-1] != '\\'): depth -= 1
                        pos += 1
                    value = text[start:pos-1]
                elif text[pos] == '"':
                    pos += 1; start = pos
                    while pos < len(text) and not (text[pos] == '"' and text[pos-1] != '\\'):
                        pos += 1
                    value = text[start:pos]; pos += 1
                else:
                    start = pos
                    while pos < len(text) and text[pos] not in ',}\n': pos += 1
                    value = text[start:pos].strip()
                fields[name] = re.sub(r'[{}]', '', value).strip()
            if key in result and result[key] != fields:
                raise ValueError(f'Conflicting bibliography key: {key}')
            result[key] = fields
    return result


class Renderer:
    def __init__(self, root, bibliography):
        self.root = root
        self.bibliography = bibtex_entries(bibliography)
        self.citations = []
        self.math = {}
        self.tables = 0
        self.figures = 0
        self.headings = 0
        self.md = mistune.create_markdown(renderer='ast', plugins=['table'])

    def protect_math(self, text):
        # Reserve unambiguous tokens before Markdown handles underscores/backslashes.
        if 'ZZLATEXMATH' in text:
            raise ValueError('Reserved math marker found in manuscript')
        pattern = re.compile(r'\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\)|(?<!\\)\$(?!\$)[^\n$]+?(?<!\\)\$')
        def sub(match):
            token = f'ZZLATEXMATH{len(self.math):06d}ZZ'
            self.math[token] = match.group()
            return token
        return pattern.sub(sub, text)

    def text(self, text):
        # Numeric citations preserve their first occurrence, independently of AST splits.
        out = []; pos = 0
        for match in re.finditer(r'\[((?:[^\]\n]*@)[^\]\n]*)\]', text):
            out.append(escape(text[pos:match.start()]))
            keys = re.findall(r'@([A-Za-z0-9_:\-]+)', match.group(1))
            for key in keys:
                if key not in self.bibliography:
                    raise ValueError(f'Unknown bibliography key: {key}')
                if key not in self.citations:
                    self.citations.append(key)
            numbers = sorted({self.citations.index(key) + 1 for key in keys})
            ranges = []
            start = end = numbers[0]
            for number in numbers[1:]:
                if number == end + 1:
                    end = number
                    continue
                ranges.append(f'{start}-{end}' if end - start >= 2 else ','.join(map(str, range(start, end + 1))))
                start = end = number
            ranges.append(f'{start}-{end}' if end - start >= 2 else ','.join(map(str, range(start, end + 1))))
            out.append('[' + ','.join(ranges) + ']')
            pos = match.end()
        out.append(escape(text[pos:]))
        return ''.join(out)

    def inline(self, nodes):
        parts = []
        for n in nodes:
            kind = n['type']; children = n.get('children', [])
            if kind == 'text': parts.append(self.text(n.get('text', n.get('raw', ''))))
            elif kind in ('strong', 'emphasis'):
                parts.append(('\\textbf{' if kind == 'strong' else '\\emph{') + self.inline(children) + '}')
            elif kind == 'codespan':
                code=escape(n.get('text',n.get('raw','')))
                code=code.replace(r'\_',r'\_\allowbreak{}').replace('.',r'.\allowbreak{}')
                parts.append('\\texttt{' + code + '}')
            elif kind in ('softbreak', 'linebreak'): parts.append('\n' if kind == 'softbreak' else '\\\\\n')
            elif kind == 'link': parts.append('\\href{' + escape(n.get('link', n.get('attrs', {}).get('url', ''))) + '}{' + self.inline(children) + '}')
            elif kind == 'image': raise ValueError('An inline image must be a standalone figure paragraph')
            else: raise ValueError(f'Unsupported inline Markdown node: {kind}')
        return ''.join(parts)

    @staticmethod
    def plain(nodes):
        return ''.join(n.get('text', n.get('raw', '')) if n['type'] == 'text' else Renderer.plain(n.get('children', [])) for n in nodes)

    def table(self, node, caption):
        self.tables += 1
        head = next(c for c in node['children'] if c['type'] == 'table_head')
        body = next(c for c in node['children'] if c['type'] == 'table_body')
        n = len(head['children']); first = 1.4 if n > 2 else .8
        weights = [first] + [(n-first)/(n-1)]*(n-1)
        # Mode columns are short; reserve width for mean/SD and confidence
        # intervals instead of allocating them the same width as a one-letter mode.
        headers=[self.plain(c.get('children',[])) for c in head['children']]
        if n==4 and 'Режим' in headers:
            weights=[1.05,.45,1.25,1.25]
        elif n == 4 and 'A, по фолдам' in headers:
            weights = [1.16, 1.02, 0.86, 0.96]
        elif n == 4 and 'Медиана, мс' in headers:
            weights = [0.96, 0.82, 1.04, 1.18]
        elif n == 2 and 'Показатель' in headers:
            weights = [1.06, 0.94]
        elif n == 2 and 'Прирост, п. п.' in headers:
            weights = [1.35, 0.65]
        elif n == 5 and 'Режим' in headers:
            weights = [0.86, 0.65, 1.64, 0.85, 1.00]
        elif n == 5 and 'Функция потерь' in headers:
            weights = [0.83, 1.02, 1.03, 1.40, 0.72]
        elif n == 5 and 'Ошибка калибровки' in headers:
            weights = [0.82, 1.10, 0.90, 0.96, 1.22]
        elif n == 6 and 'Подвыборка' in headers:
            weights = [1.50, 0.72, 0.85, 0.90, 1.21, 0.82]
        cols = ''.join(r'>{\raggedright\arraybackslash}p{\dimexpr ' + f'{w/n:.5f}' + r'\columnwidth-2\tabcolsep\relax}' for w in weights)
        rows = [' & '.join(self.inline(c.get('children', [])) for c in head['children']) + r' \\']
        rows.append(r'\midrule')
        for row in body['children']:
            cells = row['children']
            if len(cells) != n: raise ValueError('Inconsistent Markdown table width')
            rows.append(' & '.join(self.inline(c.get('children', [])) for c in cells) + r' \\')
        cap = '\\caption{' + self.text(caption) + '}\n' if caption else ''
        return '\\begin{table}[H]\n\\centering\\footnotesize\n\\setlength{\\tabcolsep}{2.5pt}\n' + cap + '\\begin{tabular}{@{}' + cols + '@{}}\n\\toprule\n' + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n\\end{table}'

    def figure(self, node):
        images = [n for n in node['children'] if n['type'] == 'image']
        if len(images) != 1: raise ValueError('Expected one image per figure')
        image = images[0]; src = image.get('src', image.get('attrs', {}).get('url', ''))
        if not (self.root / src).is_file(): raise ValueError(f'Missing figure: {src}')
        caption = image.get('alt', self.plain(image.get('children', [])))
        self.figures += 1
        attrs = self.plain(node['children'])
        label = re.search(r'\{#([^}]+)\}', attrs)
        return '\\suppressfloats[t]\n\\begin{figure}[!htb]\n\\centering\n\\includegraphics[width=\\columnwidth]{' + src.replace('\\', '/') + '}\n\\caption{' + self.text(caption) + '}\n' + ('\\label{' + label.group(1) + '}\n' if label else '') + '\\end{figure}'

    def blocks(self, nodes):
        result = []; i = 0
        while i < len(nodes):
            node = nodes[i]; kind = node['type']; children = node.get('children', [])
            if kind == 'table':
                caption = ''
                if i+1 < len(nodes) and nodes[i+1]['type'] == 'paragraph':
                    raw = self.plain(nodes[i+1].get('children', []))
                    if raw.startswith(': '): caption=raw[2:];i+=1
                result.append(self.table(node, caption))
            elif kind in ('paragraph', 'block_text'):
                if any(c['type'] == 'image' for c in children): result.append(self.figure(node))
                else:
                    raw = self.plain(children)
                    marker = raw.strip()
                    is_reference_div = marker in ('::: {#refs}', ':::') or bool(re.fullmatch(r':::\s*\{#refs\}\s*:::', marker))
                    if not is_reference_div: result.append(self.inline(children))
            elif kind == 'heading':
                self.headings += 1
                level = max(1, node.get('level', node.get('attrs', {}).get('level', 2))-1)
                raw = self.plain(children)
                raw = re.sub(r'^\d+(?:\.\d+)*\.?\s+', '', raw)
                if raw == 'Литература': result.append(self.references())
                else:
                    command = ('section' if level == 1 else 'subsection' if level == 2 else 'subsubsection')
                    if raw == 'Аннотация': command+='*'
                    result.append('\\' + command + '{' + self.text(raw) + '}')
            elif kind == 'list':
                env = 'enumerate' if node.get('ordered', node.get('attrs', {}).get('ordered')) else 'itemize'
                result.append('\\begin{' + env + '}\n' + '\n'.join('\\item ' + self.blocks(c.get('children', [])) for c in children) + '\n\\end{' + env + '}')
            elif kind == 'block_quote': result.append('\\begin{quote}\n' + self.blocks(children) + '\n\\end{quote}')
            elif kind == 'block_code': result.append('\\begin{verbatim}\n' + node.get('text', node.get('raw', '')) + '\n\\end{verbatim}')
            elif kind == 'thematic_break': result.append('\\par\\medskip\\hrule\\medskip')
            elif kind == 'block_html' and re.fullmatch(r'\s*<!--[\s\S]*?-->\s*', node.get('raw', node.get('text', ''))): pass
            elif kind not in ('blank_line', 'newline'): raise ValueError(f'Unsupported block Markdown node: {kind}')
            i += 1
        return '\n\n'.join(result)

    def references(self):
        lines = [r'\begin{thebibliography}{99}', r'\setlength{\itemsep}{0pt}\setlength{\parsep}{0pt}\setlength{\baselineskip}{0.97\baselineskip}']
        for key in self.citations:
            f = self.bibliography[key]
            if f.get('gost'):
                # The verified plain record may contain a URL too; emit it once
                # through xurl so a long address can wrap in a narrow column.
                record = re.split(r'\.\s*—\s*URL:',f['gost'],maxsplit=1)[0]
                # Preserve literal quotes through the template's TeX ligature mapping.
                text = escape(record.rstrip('.')).replace('"', r'\textquotedbl{}')
            else:
                authors = f.get('author', '').split(' and ') if f.get('author') else []
                def name(author, surname_first=False):
                    if ',' not in author: return author
                    surname, given = author.split(',',1)
                    initials = ' '.join(word[0]+'.' for word in re.findall(r'[^\W\d_]+',given,re.UNICODE))
                    return surname+', '+initials if surname_first else initials+' '+surname
                title = f.get('title','')
                lead = name(authors[0],True)+' ' if authors and ',' in authors[0] else ''
                text = escape(lead+title)
                if authors: text += ' / '+escape(', '.join(name(a) for a in authors))
                venue = f.get('journal',f.get('booktitle',f.get('organization',f.get('publisher',''))))
                if venue: text += ' // '+escape(venue)
                if not f.get('journal') and not f.get('booktitle'): text += ' : [электронный ресурс]'
                if f.get('year'): text += '. — '+escape(f['year'])
                if f.get('volume'): text += '. — Т. '+escape(f['volume'])
                if f.get('number'): text += ', № '+escape(f['number'])
                if f.get('pages'):
                    label = 'Ст.' if key in ('mohanty2016','wei2026plantseg','georgescu2026','bohram2026','solovyev2021wbf','batool2026instance','luan2026mixed','paul2025stress') else 'С.'
                    text += '. — '+label+' '+escape(f['pages'].replace('--','–'))
                if f.get('doi'): text += '. — DOI: \\href{https://doi.org/'+f['doi']+'}{'+escape(f['doi'])+'}'
            if f.get('edn'):
                text += '. — EDN ' + escape(f['edn'])
            if f.get('url'):
                text += '. — URL: \\url{'+f['url']+'}'
                if not f.get('urldate'): raise ValueError(f'Electronic source {key} lacks access date')
                date=f['urldate'].split('-')
                display='.'.join(reversed(date)) if len(date)==3 else f['urldate']
                text += ' (дата обращения: '+escape(display)+')'
            lines.append('\\bibitem{' + key + '}' + text + '.')
        lines.append(r'\end{thebibliography}')
        return '\n'.join(lines)

    def render(self, source):
        protected = self.protect_math(source)
        nodes = self.md(protected)
        result = self.blocks(nodes)
        if not any(n['type'] == 'heading' and self.plain(n.get('children', [])) == 'Литература' for n in nodes): result+='\n\n'+self.references()
        for token, formula in self.math.items(): result=result.replace(token, formula)
        if 'ZZLATEXMATH' in result: raise ValueError('Unrestored math marker')
        report = {'converter':'Mistune AST fallback', 'mistune_version':mistune.__version__,
                  'tables':self.tables, 'figures':self.figures, 'headings':self.headings,
                  'citations_in_order':self.citations, 'math_fragments_preserved':len(self.math),
                  'bibliography_paths':[str(p) for p in self.root.glob('references*.bib')]}
        return result, report


def convert(source, root, bibliography):
    return Renderer(root, bibliography).render(source)
