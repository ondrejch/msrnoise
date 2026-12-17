"""Generate tests/fixtures/iet_book_nb_oracle.json: the decimated oracle of the IET book
companion notebooks (TASK-20261012-01 P1, OQ-2 (b); tests/test_literature_iet.py, A1-A3).

Source, used with the author's permission relayed by the owner (2026-10-12): I. Pazsit,
*IET_book* (companion files of I. Pazsit, H.-N. Tran, Z. Elter (eds.), *Surveillance and
Diagnostics of Next Generation Nuclear Reactors*, IET 2025, doi:10.1049/PBPO233E),
https://github.com/imre-chalmers-se/IET_book, commit
4c73e8281f5e2917e8ad6767561d111fe545391c, files ``twogroup_unified.nb`` (git blob
c2b6ed20fd3f91a401c745d1f9278b2b60d15027) and ``twogroup.nb`` (git blob
fd1a1191877c4c42c4cd565fbadc5d9041511711). The repository has no LICENSE; only derived
numbers (stored plot coordinates, decimated) are committed, never the notebooks.

Written by the test author: stdlib only, no msrnoise, no numpy, and the notebooks are
never evaluated. The notebook text is untrusted data: run this script from outside the
download directory with ``python3 -I``, passing the copies by path:

    python3 -I tests/fixtures/make_iet_book_nb_fixture.py \
        <dir>/twogroup_unified.nb <dir>/twogroup.nb tests/fixtures/iet_book_nb_oracle.json

(``--full`` keeps every stored point instead, for checks under 00runs/ only; the full
extraction is not committed.)

Each input is checked against its pinned sha256 and git blob sha1 before it is read.

Method (the test author's own reader):
* a bracket tokenizer of the Mathematica box text (strings with backslash escapes and
  nested comments skipped; ``head[...]`` calls, ``{...}`` lists, comma-separated
  arguments) builds the box tree of the whole notebook;
* every ``GraphicsBox`` is attributed to its enclosing ``Cell`` and that cell's
  ``CellLabel``; the plot is the GraphicsBox of the cell with a ``LineBox`` of more than
  two points (legend swatches have two);
* the primitives (first argument) are walked with Mathematica's directive scoping: a
  colour directive (``RGBColor[...]``, also inside ``Directive[...]``) holds for the rest
  of its list and nested lists; ``TagBox[expr, Annotation[#, "Charting`Private`Tag#k"]&]``
  marks expr as the k-th function of the plot command's list (the component map is that
  list order, read from the plot's input cell and checked below); ``InterpretationBox``
  and ``TagBox`` are walked through their first argument only, so the dynamic-highlight
  copy (``Line[...]`` inside ``DynamicBox``) is never read;
* ``LineBox[CompressedData["1:..."]]``: base64 of zlib data ``!boR`` + ``e`` (machine
  reals) + rank (int32 LE) + dims (int32 LE) + float64 LE values; an explicit
  ``LineBox[{{x, y}, ...}]`` is read as numbers; a rank-3 array or a list of point lists
  gives several segments. Segments are numbered per plot in document order;
* decimation (OQ-2): point indices i with i % 10 == 0, plus the last point of each
  segment. Every point carries the notebook blob sha, the cell label, the segment and
  point indices, the colour and the component. The sha256 of every complete segment
  (float64 LE, x0 y0 x1 y1 ...) and its length are recorded, so the extraction can be
  re-derived and checked against the notebooks.

Axes: x plots store (x [cm], value); log axes store natural logarithms (LogLogPlot: (ln
omega, ln |G|); LogLinearPlot: (ln omega, degrees)); phases are ArgDeg[z] = Arg[z] 180/pi
(In[120] of twogroup_unified.nb), of the quantity named in ``quantity``.
"""
import base64
import hashlib
import json
import re
import struct
import sys
import zlib

REPOSITORY = 'https://github.com/imre-chalmers-se/IET_book'
COMMIT = '4c73e8281f5e2917e8ad6767561d111fe545391c'
NOTEBOOKS = {
    'twogroup_unified.nb': {
        'blob': 'c2b6ed20fd3f91a401c745d1f9278b2b60d15027',
        'sha256': '291cdaa92af563ffae4622c61768569071c6df7bccffe33c2024431e954f2b1f',
        'bytes': 1139981},
    'twogroup.nb': {
        'blob': 'fd1a1191877c4c42c4cd565fbadc5d9041511711',
        'sha256': '2e429416d882c62203872cbb0ed55bfe442b7f7e5244e15bbae0f571ba832fd6',
        'bytes': 922804},
}

U, T = 'twogroup_unified.nb', 'twogroup.nb'
OM = r'\[Omega]'
DAG = r'\[Dagger]'

# The plots of record (card TASK-20261012-01 F3, F4; A1-A3), the test author's reading of
# each plot's input cell. 'tags' maps the Charting tag k (the k-th function of the plot
# command's list) to the plotted quantity; 'colours' is the PlotStyle where given.
# 'input_must_contain' are substrings of the input cell's flattened box strings
# (whitespace removed) that pin x0, omega and the list order.
PLOTS = [
    dict(nb=U, cell='Out[145]', input='In[142]', axis='x', kind='abs', x0=100, omega=10,
         label_must_contain=['100,[Omega]=10rad/sec'],
         tags={1: 'G11', 2: 'G12', 3: 'G21', 4: 'G22'},
         colours={1: 'RGBColor[0,0,1]', 2: 'RGBColor[0,1,0]', 3: 'RGBColor[1,0.5,0]',
                  4: 'RGBColor[1,0,0]'},
         input_must_contain=[
             'x0=100;' + OM + '=10;',
             'Plot[{Abs[G11[x,x0,' + OM + ']],Abs[G12[x,x0,' + OM + ']],Abs[G21[x,x0,'
             + OM + ']],Abs[G22[x,x0,' + OM + ']]},{x,-a,a}',
             'PlotStyle->{Blue,Green,Orange,Red}']),
    dict(nb=U, cell='Out[150]', input='In[148]', axis='x', kind='argdeg', x0=0, omega=10,
         label_must_contain=['0,[Omega]=10rad/sec'],
         tags={1: '-G11', 2: '-G12', 3: '-G21', 4: '-G22'},
         colours={1: 'RGBColor[0,0,1]', 2: 'RGBColor[0,1,0]', 3: 'RGBColor[1,0.5,0]',
                  4: 'RGBColor[1,0,0]'},
         input_must_contain=[
             'x0=00;' + OM + '=10;',
             'Plot[{ArgDeg[-G11[x,x0,' + OM + ']],ArgDeg[-G12[x,x0,' + OM
             + ']],ArgDeg[-G21[x,x0,' + OM + ']],ArgDeg[-G22[x,x0,' + OM
             + ']]},{x,-a,a}',
             'PlotStyle->{Blue,Green,Orange,Red}']),
    dict(nb=U, cell='In[137]', input='In[134]', axis='x', kind='abs', x0=0, omega=10,
         label_must_contain=['=0,[Omega]=10rad/sec'],
         tags={1: 'G11-G12'}, colours={},
         input_must_contain=['x0=0;' + OM + '=10;',
                             'Plot[Abs[G11[x,x0,' + OM + ']-G12[x,x0,' + OM
                             + ']],{x,-a,a}']),
    dict(nb=U, cell='Out[151]', input='In[151]', axis='x', kind='argdeg', x0=0, omega=10,
         label_must_contain=['=0,[Omega]=10rad/sec'],
         tags={1: '-G11+G12'}, colours={},
         input_must_contain=['x0=0;' + OM + '=10;',
                             'Plot[ArgDeg[-G11[x,x0,' + OM + ']+G12[x,x0,' + OM
                             + ']],{x,-a,a}']),
    dict(nb=U, cell='Out[152]', input='In[152]', axis='x', kind='abs', x0=0, omega=10,
         label_must_contain=['=0,[Omega]=10rad/sec'],
         tags={1: 'G21-G22'}, colours={},
         input_must_contain=['x0=0;' + OM + '=10;',
                             'Plot[Abs[G21[x,x0,' + OM + ']-G22[x,x0,' + OM
                             + ']],{x,-a,a}']),
    dict(nb=U, cell='Out[153]', input='In[153]', axis='x', kind='argdeg', x0=0, omega=10,
         label_must_contain=['=0,[Omega]=10rad/sec'],
         tags={1: '-G21+G22'}, colours={},
         input_must_contain=['x0=0;' + OM + '=10;',
                             'Plot[ArgDeg[-G21[x,x0,' + OM + ']+G22[x,x0,' + OM
                             + ']],{x,-a,a}']),
    dict(nb=U, cell='Out[157]', input='In[156]', axis='ln_omega', kind='ln_abs', x=100,
         label_must_contain=['=0,x=100'],
         x0=0, tags={1: 'G11', 2: 'G12', 3: 'G21', 4: 'G22'},
         colours={1: 'RGBColor[0,0,1]', 2: 'RGBColor[0,1,0]', 3: 'RGBColor[1,0.5,0]',
                  4: 'RGBColor[1,0,0]'},
         input_must_contain=[
             'x0=0;x=100;',
             'LogLogPlot[{Abs[G11[x,x0,' + OM + ']],Abs[G12[x,x0,' + OM
             + ']],Abs[G21[x,x0,' + OM + ']],Abs[G22[x,x0,' + OM + ']]},{' + OM
             + ',5*^-2,2*^4}',
             'PlotStyle->{Blue,Green,Orange,Red}']),
    dict(nb=U, cell='Out[167]', input='In[166]', axis='ln_omega', kind='argdeg', x=100,
         label_must_contain=['=0,x=100'],
         x0=0, tags={1: '-G11', 2: '-G12', 3: '-G21', 4: '-G22'},
         colours={1: 'RGBColor[0,0,1]', 2: 'RGBColor[0,1,0]', 3: 'RGBColor[1,0.5,0]',
                  4: 'RGBColor[1,0,0]'},
         input_must_contain=[
             'x0=0;x=100;',
             'LogLinearPlot[{ArgDeg[-G11[x,x0,' + OM + ']],ArgDeg[-G12[x,x0,' + OM
             + ']],ArgDeg[-G21[x,x0,' + OM + ']],ArgDeg[-G22[x,x0,' + OM + ']]},{'
             + OM + ',5*^-2,2*^4}',
             'PlotStyle->{Blue,Green,Orange,Red}']),
    # twogroup.nb (oracle O2, BKP 1979 data, chi = (1, 0); disclosed post-look selection)
    dict(nb=T, cell='Out[222]', input='In[222]', axis='x', kind='abs', x0=0, omega=10,
         label_must_contain=['[Omega]=10rad/s'],
         tags={1: 'G11', 2: 'G21', 3: 'G12', 4: 'G22'}, colours={},
         input_must_contain=[
             'x0=0;' + OM + '=10;',
             'Plot[{Abs[G11[x,x0,' + OM + ']],Abs[G21[x,x0,' + OM + ']],Abs[G12[x,x0,'
             + OM + ']],Abs[G22[x,x0,' + OM + ']]},{x,-a,a}']),
    dict(nb=T, cell='Out[223]', input='In[223]', axis='x', kind='abs', x0=0, omega=10,
         label_must_contain=['[Omega]=10rad/s'],
         tags={1: 'G21-G22'}, colours={},
         input_must_contain=['x0=0;' + OM + '=10;',
                             'Plot[Abs[G21[x,x0,' + OM + ']-G22[x,x0,' + OM
                             + ']],{x,-a,a}']),
    dict(nb=T, cell='Out[59]', input='In[59]', axis='x', kind='abs', x0=0, omega=10,
         tags={1: 'G11dag', 2: 'G21dag', 3: 'G12dag', 4: 'G22dag'}, colours={},
         input_must_contain=[
             'x0=0;' + OM + '=10;',
             'Plot[{Abs[G11' + DAG + '[x,x0,' + OM + ']],Abs[G21' + DAG + '[x,x0,' + OM
             + ']],Abs[G12' + DAG + '[x,x0,' + OM + ']],Abs[G22' + DAG + '[x,x0,' + OM
             + ']]},{x,-a,a}']),
    dict(nb=T, cell='Out[63]', input='In[63]', axis='x', kind='abs', x0=0, omega=10,
         tags={1: 'G22dag', 2: 'G22'}, colours={},
         input_must_contain=[
             'Plot[{Abs[G22' + DAG + '[x,x0,' + OM + ']],Abs[G22[x,x0,' + OM
             + ']]},{x,-a,a}']),
    dict(nb=T, cell='Out[120]', input='In[119]', axis='ln_omega', kind='ln_abs', x=0, x0=0,
         tags={1: 'G11', 2: 'G21', 3: 'G12', 4: 'G22'}, colours={},
         input_must_contain=[
             'x=0;x0=0;',
             'LogLogPlot[{Abs[G11[x,x0,' + OM + ']],Abs[G21[x,x0,' + OM
             + ']],Abs[G12[x,x0,' + OM + ']],Abs[G22[x,x0,' + OM + ']]},{' + OM
             + ',1*^-3,1*^3}']),
]


# ------------------------------------------------------------------ box-text tree

class Node:
    __slots__ = ('kind', 'head', 'args', 'parent', 'pos')

    def __init__(self, kind, head, parent, pos):
        self.kind, self.head, self.parent, self.pos = kind, head, parent, pos
        self.args = [[]]          # arguments; each a list of pieces (kind, value)


_IDENT = re.compile(r'([A-Za-z$][A-Za-z0-9$`]*)\s*$')


def parse(text):
    """The box tree of a notebook: pieces ('raw', text), ('str', literal) and
    ('node', Node); comments dropped. Raises SyntaxError on unbalanced brackets."""
    root = Node('root', '', None, 0)
    top, i, n, raw = root, 0, len(text), []

    def flush():
        if raw:
            top.args[-1].append(('raw', ''.join(raw)))
            raw.clear()

    while i < n:
        c = text[i]
        if c == '"':
            flush()
            j, buf = i + 1, []
            while text[j] != '"':
                step = 2 if text[j] == '\\' else 1
                buf.append(text[j:j + step])
                j += step
            top.args[-1].append(('str', ''.join(buf)))
            i = j + 1
        elif text.startswith('(*', i):
            depth, j = 1, i + 2
            while depth:
                if text.startswith('(*', j):
                    depth, j = depth + 1, j + 2
                elif text.startswith('*)', j):
                    depth, j = depth - 1, j + 2
                else:
                    j += 1
            i = j
        elif c in '[{':
            head = ''
            if c == '[':
                pending = ''.join(raw)
                m = _IDENT.search(pending)
                if m:
                    head, pending = m.group(1), pending[:m.start()]
                raw.clear()
                if pending:
                    raw.append(pending)
            flush()
            node = Node('call' if c == '[' else 'list', head, top, i)
            top.args[-1].append(('node', node))
            top = node
            i += 1
        elif c in ']}':
            flush()
            if top.kind != ('call' if c == ']' else 'list'):
                raise SyntaxError(f'unbalanced {c!r} at offset {i}')
            top = top.parent
            i += 1
        elif c == ',':
            flush()
            top.args.append([])
            i += 1
        else:
            raw.append(c)
            i += 1
    flush()
    if top is not root:
        raise SyntaxError('unclosed bracket at the end of the file')
    return root


def nodes(arg):
    return [v for k, v in arg if k == 'node']


def walk(node):
    yield node
    for arg in node.args:
        for v in nodes(arg):
            yield from walk(v)


def cell_label(cell):
    for arg in cell.args:
        for k, (kind, val) in enumerate(arg):
            if (kind == 'raw' and val.strip() == 'CellLabel->' and k + 1 < len(arg)
                    and arg[k + 1][0] == 'str'):
                return arg[k + 1][1]
    return None


def enclosing_cell(node):
    p = node.parent
    while p is not None and not (p.kind == 'call' and p.head == 'Cell'):
        p = p.parent
    return p


def flat_strings(node, out):
    for arg in node.args:
        for kind, val in arg:
            if kind == 'str':
                out.append(val)
            elif kind == 'node':
                if val.kind == 'call' and val.head in ('InterpretationBox', 'TagBox',
                                                      'GraphicsBox', 'TemplateBox'):
                    continue
                flat_strings(val, out)


def input_text(cell):
    out = []
    for v in nodes(cell.args[0]):
        flat_strings(v, out)
    return re.sub(r'\s', '', ''.join(out))


def node_text(text, node):
    """The raw source text of a call node, whitespace removed."""
    start = node.pos - len(node.head)
    depth, j = 0, node.pos
    while True:
        c = text[j]
        if c == '"':
            j += 1
            while text[j] != '"':
                j += 2 if text[j] == '\\' else 1
        elif c in '[{':
            depth += 1
        elif c in ']}':
            depth -= 1
            if depth == 0:
                return re.sub(r'\s', '', text[start:j + 1])
        j += 1


# ------------------------------------------------------------------ numbers and data

_NUM = re.compile(r'^[+-]?(\d+\.?\d*|\.\d+)(`[\d.]*)?(\*\^[+-]?\d+)?$')


def number(raw):
    s = re.sub(r'\s', '', raw)
    if not _NUM.match(s):
        raise ValueError(f'not a number: {raw!r}')
    s = re.sub(r'`[\d.]*', '', s).replace('*^', 'e')
    return float(s)


def decode_compressed(s):
    s = re.sub(r'\s', '', s.replace('\\\n', '').replace('\\\r\n', ''))
    if not s.startswith('1:'):
        raise ValueError('not a CompressedData "1:" string')
    raw = zlib.decompress(base64.b64decode(s[2:]))
    if raw[:4] != b'!boR' or raw[4:5] != b'e':
        raise ValueError(f'unexpected CompressedData header {raw[:8]!r}')
    rank = struct.unpack_from('<i', raw, 5)[0]
    dims = struct.unpack_from(f'<{rank}i', raw, 9)
    off, count = 9 + 4 * rank, 1
    for d in dims:
        count *= d
    if len(raw) != off + 8 * count:
        raise ValueError('CompressedData length mismatch')
    vals = struct.unpack_from(f'<{count}d', raw, off)
    if rank == 2 and dims[1] == 2:
        return [[(vals[2 * i], vals[2 * i + 1]) for i in range(dims[0])]]
    if rank == 3 and dims[2] == 2:
        n = dims[1]
        return [[(vals[2 * (s * n + i)], vals[2 * (s * n + i) + 1]) for i in range(n)]
                for s in range(dims[0])]
    raise ValueError(f'unexpected CompressedData dims {dims}')


def explicit_points(lst):
    """{{x, y}, ...} -> [[(x, y), ...]]; {{{x, y}, ...}, ...} -> several segments."""
    items = [nodes(a) for a in lst.args if nodes(a)]
    if not items:
        return []
    if all(len(it) == 1 and it[0].kind == 'list' and
           all(not nodes(b) for b in it[0].args) for it in items):
        seg = []
        for it in items:
            pair = [number(''.join(v for k, v in b if k == 'raw')) for b in it[0].args]
            if len(pair) != 2:
                raise ValueError('a point is not a pair')
            seg.append(tuple(pair))
        return [seg]
    out = []
    for it in items:
        out.extend(explicit_points(it[0]))
    return out


def linebox_segments(node):
    arg = node.args[0]
    ns = nodes(arg)
    if len(ns) != 1:
        raise ValueError('LineBox with an unexpected argument')
    a = ns[0]
    if a.kind == 'call' and a.head == 'CompressedData':
        strs = [v for k, v in a.args[0] if k == 'str']
        return decode_compressed(strs[0])
    if a.kind == 'list':
        return explicit_points(a)
    raise ValueError(f'LineBox of {a.head!r}')


COLOUR_HEADS = ('RGBColor', 'Hue', 'GrayLevel', 'CMYKColor')


def colour_of(text, node):
    if node.kind == 'call' and node.head in COLOUR_HEADS:
        return node_text(text, node)
    if node.kind == 'call' and node.head == 'Directive':
        found = None
        for arg in node.args:
            for v in nodes(arg):
                c = colour_of(text, v)
                if c:
                    found = c
        return found
    return None


def tag_of(arg):
    """Annotation[#, "Charting`Private`Tag#k"]& in a TagBox's second argument."""
    for v in nodes(arg):
        if v.kind == 'call' and v.head == 'Annotation':
            for arg in v.args[1:]:
                for k, s in arg:
                    m = re.fullmatch(r'Charting`Private`Tag#(\d+)', s) if k == 'str' else None
                    if m:
                        return int(m.group(1))
    return None


def primitives(text, node, colour, tag, out):
    if node.kind == 'list':
        cur = colour
        for arg in node.args:
            for v in nodes(arg):
                c = colour_of(text, v)
                if c is not None:
                    cur = c
                    continue
                primitives(text, v, cur, tag, out)
        return
    if node.kind != 'call':
        return
    if node.head == 'LineBox':
        for seg in linebox_segments(node):
            out.append((colour, tag, seg))
    elif node.head == 'TagBox':
        t = tag_of(node.args[1]) if len(node.args) > 1 else None
        t = tag if t is None else t
        for v in nodes(node.args[0]):
            primitives(text, v, colour, t, out)
    elif node.head in ('InterpretationBox', 'GraphicsGroupBox', 'Annotation'):
        for v in nodes(node.args[0]):
            primitives(text, v, colour, tag, out)
    elif node.head == 'StyleBox':
        cur = colour
        for arg in node.args[1:]:
            for v in nodes(arg):
                c = colour_of(text, v)
                if c is not None:
                    cur = c
        for v in nodes(node.args[0]):
            primitives(text, v, cur, tag, out)
    # every other head (DynamicBox, PointBox, TextBox, InsetBox, ...) holds no curve


def segment_sha(seg):
    flat = [v for p in seg for v in p]
    return hashlib.sha256(struct.pack(f'<{len(flat)}d', *flat)).hexdigest()


def git_blob(data):
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


def plot_label(text, gbox):
    """The stored PlotLabel string of a GraphicsBox, if any (flattened)."""
    for arg in gbox.args[1:]:
        for k, (kind, val) in enumerate(arg):
            if kind == 'raw' and val.strip().startswith('PlotLabel') and k + 1 < len(arg):
                out = []
                for kk, vv in arg[k + 1:]:
                    if kk == 'str':
                        out.append(vv)
                    elif kk == 'node':
                        flat_strings(vv, out)
                return re.sub(r'\s+', ' ', ''.join(out)).strip()
    return None


def extract(path, name):
    data = open(path, 'rb').read()
    pin = NOTEBOOKS[name]
    if (len(data) != pin['bytes'] or hashlib.sha256(data).hexdigest() != pin['sha256']
            or git_blob(data) != pin['blob']):
        raise SystemExit(f'{path}: not the pinned {name} (size, sha256 or git blob differs)')
    text = data.decode('utf-8')
    root = parse(text)
    cells = {}
    for node in walk(root):
        if node.kind == 'call' and node.head == 'Cell':
            lab = cell_label(node)
            if lab:
                cells.setdefault(lab.rstrip(':=').rstrip('='), []).append(node)
    graphics = {}
    for node in walk(root):
        if node.kind == 'call' and node.head == 'GraphicsBox':
            cell = enclosing_cell(node)
            lab = cell_label(cell) if cell is not None else None
            if lab is None:
                continue
            out = []
            for v in nodes(node.args[0]):
                primitives(text, v, None, None, out)
            if any(len(seg) > 2 for _, _, seg in out):
                graphics.setdefault(lab.rstrip(':=').rstrip('='), []).append((node, out))
    return text, cells, graphics


def main(argv):
    argv = list(argv)
    every = 10
    if '--full' in argv:          # every stored point (00runs/ checks only; never committed)
        argv.remove('--full')
        every = 1
    if len(argv) != 4:
        raise SystemExit(__doc__)
    paths = {U: argv[1], T: argv[2]}
    parsed = {name: extract(p, name) for name, p in paths.items()}
    plots, rows = [], []
    for spec in PLOTS:
        text, cells, graphics = parsed[spec['nb']]
        blob = NOTEBOOKS[spec['nb']]['blob']
        found = graphics.get(spec['cell'], [])
        if len(found) != 1:
            raise SystemExit(f"{spec['nb']} {spec['cell']}: {len(found)} plot GraphicsBoxes")
        gbox, prims = found[0]
        inp = cells.get(spec['input'], [])
        if len(inp) != 1:
            raise SystemExit(f"{spec['nb']} {spec['input']}: {len(inp)} cells")
        itext = input_text(inp[0])
        for sub in spec['input_must_contain']:
            if sub not in itext:
                raise SystemExit(f"{spec['nb']} {spec['input']}: input lacks {sub!r}")
        segs = []
        for k, (colour, tag, seg) in enumerate(prims):
            if tag not in spec['tags']:
                raise SystemExit(f"{spec['cell']} segment {k}: tag {tag} not in the map")
            if spec['colours'] and colour != spec['colours'][tag]:
                raise SystemExit(f"{spec['cell']} segment {k}: colour {colour} for tag {tag}")
            comp = spec['tags'][tag]
            segs.append({'segment': k, 'tag': tag, 'colour': colour, 'component': comp,
                         'points': len(seg), 'sha256_f64le': segment_sha(seg),
                         'x_range': [min(p[0] for p in seg), max(p[0] for p in seg)]})
            for i, (x, y) in enumerate(seg):
                if i % every == 0 or i == len(seg) - 1:
                    rows.append([blob, spec['cell'], k, i, colour, comp, x, y])
        label = plot_label(text, gbox)
        clean = re.sub(r'[\s\\"]', '', label or '')
        for sub in spec.get('label_must_contain', []):
            if sub not in clean:
                raise SystemExit(f"{spec['cell']}: stored PlotLabel lacks {sub!r}: {clean!r}")
        line = text.count('\n', 0, gbox.pos) + 1
        meta = {key: spec[key] for key in ('cell', 'input', 'axis', 'kind', 'x', 'x0', 'omega')
                if key in spec}
        meta.update(notebook=spec['nb'], blob=blob, graphics_line=line,
                    tags={str(k): v for k, v in spec['tags'].items()},
                    label_checked=spec.get('label_must_contain', []), segments=segs)
        plots.append(meta)
    doc = {
        'description': 'Decimated stored plot coordinates of the IET book companion '
                       'notebooks (TASK-20261012-01 P1, OQ-2 (b)); derived numbers only, '
                       'used with the author\'s permission relayed by the owner '
                       '(2026-10-12); the notebooks are not redistributed.',
        'generator': 'tests/fixtures/make_iet_book_nb_fixture.py (python3 -I, stdlib only)',
        'repository': REPOSITORY, 'commit': COMMIT,
        'notebooks': NOTEBOOKS,
        'decimation': (f'point indices i % {every} == 0 of every stored segment, plus its '
                       'last point'),
        'axes': {'x': '(x [cm], value)', 'ln_omega': '(ln omega [rad/s], value)',
                 'abs': '|quantity|', 'ln_abs': 'ln |quantity|',
                 'argdeg': 'Arg[quantity] 180/pi (degrees, in (-180, 180])'},
        'plots': plots,
        'columns': ['blob', 'cell', 'segment', 'point', 'colour', 'component', 'x', 'y'],
        'rows': rows,
    }
    body = dict(doc)
    del body['rows']
    head = json.dumps(body, indent=1)
    assert head.endswith('\n}')
    lines = ',\n'.join('  ' + json.dumps(r, separators=(',', ':')) for r in rows)
    with open(argv[3], 'w', encoding='utf-8') as f:
        f.write(head[:-2] + ',\n "rows": [\n' + lines + '\n ]\n}\n')
    print(f'{len(plots)} plots, {sum(len(p["segments"]) for p in plots)} segments, '
          f'{len(rows)} points -> {argv[3]}')


if __name__ == '__main__':
    main(sys.argv)
