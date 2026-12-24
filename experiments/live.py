"""Shows the output of the experiments inside a notebook while they run.

log(command)          the output line by line
progress(runs)        one row with a bar for each command
training(command)     the epochs as a table, next to the curves they draw
lines, notes, panes, table, heading, check    the same look for text that is already there
"""
import codecs
import os
import re
import subprocess
import time
from html import escape

from IPython.display import HTML, display

STYLE = """<style>
.lv{--a:#2c5f9e;--w:#b5452c;--m:rgba(128,128,128,.95);--r:rgba(128,128,128,.35);max-width:900px;margin:6px 0 14px;font:14px/1.5 "Source Sans 3",Roboto,Arial,sans-serif}
html[theme=dark] .lv{--a:#8ab4f0;--w:#f0957c}
.lv pre,.lv code{font:12.5px/1.6 "Roboto Mono",Menlo,"DejaVu Sans Mono",monospace;margin:0;background:none;color:inherit;white-space:pre-wrap;padding:0}
.lv .box{border-top:1px solid var(--r);border-bottom:1px solid var(--r);padding:8px 0;overflow-x:auto}.lv .box>pre{white-space:pre}
.lv .m{color:var(--m)}.lv .a{color:var(--a)}.lv .w{color:var(--w)}.lv b{font-weight:600}.lv .s{color:var(--m);margin-top:6px}
.lv h4{font:600 16px/1.4 "Source Serif 4",Georgia,serif;margin:8px 0 4px;padding:0}
.lv table{border-collapse:collapse;font-variant-numeric:tabular-nums;border:0;margin:0}.lv tr,.lv tbody tr:nth-child(odd){background:none}
.lv th,.lv td{border:0;padding:3px 12px 3px 0;text-align:right;font-weight:400;background:none;color:inherit}.lv th:first-child,.lv td:first-child{text-align:left}
.lv thead th{color:var(--m);border-bottom:1px solid var(--r)}
.lv .j{font-family:"Source Serif 4",Georgia,serif;font-size:15px;border-top:2px solid;border-bottom:2px solid}.lv .j thead th{color:inherit;border-bottom:1px solid}.lv .j .sum td{font-weight:600}
.lv .p{width:100%}.lv .p tbody tr+tr td{border-top:1px solid var(--r)}.lv .bar{width:32%}.lv .bar i{display:block;height:3px;background:var(--r)}.lv .bar i i{background:var(--a)}
.lv .two{display:flex;flex-wrap:wrap;gap:8px 28px;align-items:flex-start}.lv .two>*{flex:1 1 360px;min-width:0}
.lv .n{display:grid;grid-template-columns:3fr 2fr;gap:0 24px;padding:6px 0;border-top:1px solid var(--r)}
.lv svg{width:100%;height:auto;display:block}.lv svg text{font-size:12px;fill:var(--m)}.lv summary{cursor:pointer;color:var(--a)}
</style>"""
ANSI = re.compile(r"\x1b\[[\d;]*[A-Za-z]")
WORDS = re.compile(r"\b(UNSAFE|FAILED|ERROR|TIMEOUT|Error|Traceback)\b|\b(SAFE|PASSED)\b|(✔)|(✘)")


def _html(body):
    return HTML(f'{STYLE}<div class="lv">{body}</div>')


def _color(line):
    def mark(m):
        good = m.group(2) or m.group(3)
        return f'<span class="{"a" if good else "w"}">{m.group(0)}</span>'
    return WORDS.sub(mark, escape(line, quote=False))


def _clock(seconds):
    return f"{seconds:.1f} s" if seconds < 60 else f"{int(seconds // 60)} min {int(seconds % 60)} s" if seconds < 3600 else f"{seconds / 3600:.1f} h"


def _number(n):
    return f"{int(n):,}".replace(",", " ")


class _Screen:
    """One output cell that is redrawn at most four times a second."""

    def __init__(self):
        self.handle = display(_html(""), display_id=True)
        self.last = 0.0

    def draw(self, body, force=False):
        if force or time.time() - self.last > 0.25:
            self.handle.update(_html(body()))
            self.last = time.time()


def _run(command, seen):
    """Run a shell command and call seen(lines) whenever something new was printed. A carriage return replaces the line."""
    p = subprocess.Popen(command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         env={**os.environ, "PYTHONUNBUFFERED": "1"})
    decode, lines, current, fresh = codecs.getincrementaldecoder("utf-8")("replace").decode, [], "", False
    try:
        while chunk := os.read(p.stdout.fileno(), 65536):
            for part in re.split(r"(\r\n|\n|\r)", ANSI.sub("", decode(chunk))):
                if part in ("\n", "\r\n"):
                    lines.append(current)
                    current, fresh = "", False
                elif part == "\r":
                    fresh = True
                elif part:
                    current, fresh = part if fresh else current + part, False
            seen(lines + [current] if current else lines)
    except BaseException:
        p.terminate()
        raise
    finally:
        p.stdout.close()
        code = p.wait()
    return code, lines + [current] if current else lines


def _end(code):
    return "" if code == 0 else f' <span class="w">The command stopped with exit code {code}.</span>'


def _failed(code, lines):
    return "" if code == 0 else f'<div class="box"><pre>{_color(chr(10).join(lines[-30:]))}</pre></div>'


def log(command, title=None, tail=16):
    """Run a command and show its last lines while it runs. All lines can be opened at the end. Returns the exit code."""
    screen, start, state = _Screen(), time.time(), {"lines": []}

    def body(end=None):
        L = state["lines"]
        text = _color("\n".join(L[-tail:])) or " "
        more = "" if end is None or len(L) <= tail else f'<details><summary>all {len(L)} lines</summary><pre>{_color(chr(10).join(L))}</pre></details>'
        return (f'<pre class="m">{escape(title or command)}</pre><div class="box"><pre>{text}</pre></div>'
                f'<div class="s">{"running, " if end is None else ""}{_clock(time.time() - start)}{end or ""}</div>{more}')

    def seen(lines):
        state["lines"] = lines
        screen.draw(body)

    code, state["lines"] = _run(command, seen)
    screen.draw(lambda: body(_end(code)), force=True)
    return code


def progress(runs):
    """Run (name, command) pairs one after the other. Every run is one row. Returns True if all of them finished."""
    screen, good = _Screen(), True
    rows = [{"name": name, "done": 0, "total": 0, "safe": None, "unsafe": None, "time": None} for name, _ in runs]

    def body():
        out = ""
        for r in rows:
            cells = [_number(r["done"]) if r["total"] else "", *("" if r[k] is None else _number(r[k]) for k in ("safe", "unsafe")),
                     "" if r["time"] is None else _clock(r["time"])]
            width = 100 * r["done"] / r["total"] if r["total"] else 0
            out += (f'<tr{"" if r["time"] is not None else " class=m"}><td>{escape(r["name"])}</td><td class="bar"><i><i style="width:{width:.1f}%"></i></i></td>'
                    + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
        return f'<table class="p"><thead><tr><th></th><th></th><th>queries</th><th>safe</th><th>unsafe</th><th>time</th></tr></thead><tbody>{out}</tbody></table>'

    for row, (name, command) in zip(rows, runs):
        start = time.time()

        def seen(lines):
            row["time"] = time.time() - start
            for line in lines[-2:]:
                if m := re.search(r"(\d+)/(\d+) \[", line):
                    row["done"], row["total"] = int(m[1]), int(m[2])
                if m := re.search(r"safe (\d+)\s+unsafe (\d+)", line) or re.search(r"(\d+) safe, (\d+) unsafe", line):
                    row["safe"], row["unsafe"] = int(m[1]), int(m[2])
            screen.draw(body)

        code, lines = _run(command, seen)
        seen(lines)
        screen.draw(body, force=True)
        if code:
            good = False
            display(_html(f'<div>{escape(name)}{_end(code)}</div>{_failed(code, lines)}'))
    return good


EPOCH = re.compile(r"epoch\s+(\d+)/(\d+)\s+lr ([\d.]+)\s+loss ([\d.]+|nan)\s+train ([\d.]+)%\s+test ([\d.]+)%\s+([\d.]+) s")


def _curves(E, total):
    x, y, z = (lambda e: 42 + 390 * e / total), (lambda p: 210 - 1.9 * p), (lambda r: 282 - 420 * r)
    s = "".join(f'<path d="M42 {y(p)}H432" stroke="var(--r)"/><text x="36" y="{y(p) + 4}" text-anchor="end">{p}%</text>' for p in (0, 25, 50, 75, 100))
    s += f'<path d="M42 {z(0)}H432" stroke="var(--r)"/><text x="36" y="{z(.1) + 4}" text-anchor="end">0.1</text><text x="36" y="{z(0) + 4}" text-anchor="end">0</text>'
    s += "".join(f'<text x="{x(total * k / 4)}" y="300" text-anchor="middle">{total * k / 4:g}</text>' for k in range(5))
    for f, color, width in ((lambda e: y(e[4]), "var(--m)", 1.6), (lambda e: y(e[5]), "var(--a)", 2), (lambda e: z(e[2]), "currentColor", 1.2)):
        s += f'<path fill="none" stroke="{color}" stroke-width="{width}" d="M' + "L".join(f"{x(e[0]):.1f} {f(e):.1f}" for e in E) + '"/>'
    s += f'<text x="428" y="{y(22)}" text-anchor="end" style="fill:var(--a)">test {E[-1][5]:.1f}%</text><text x="428" y="{y(12)}" text-anchor="end">training {E[-1][4]:.1f}%</text>'
    return f'<svg viewBox="0 0 450 306" role="img" aria-label="Accuracy and learning rate by epoch">{s}<text x="428" y="{z(.1) + 4}" text-anchor="end">learning rate</text></svg>'


def training(command, tail=12):
    """Run the training and show one row per epoch next to the curves. Returns the exit code."""
    screen, start, state = _Screen(), time.time(), {"epochs": [], "total": 1, "last": ""}

    def table(E):
        rows = "".join(f"<tr><td>{e[0]}</td><td>{e[3]:.3f}</td><td>{e[4]:.1f}%</td><td><b>{e[5]:.1f}%</b></td><td>{e[6]:.1f} s</td></tr>" for e in E)
        return f"<table><thead><tr><th>epoch</th><th>loss</th><th>training</th><th>test</th><th>time</th></tr></thead><tbody>{rows}</tbody></table>"

    def body(end=None):
        E = state["epochs"]
        if not E:
            return f'<div class="box"><pre>{_color(state["last"]) or "starting"}</pre></div><div class="s">{_clock(time.time() - start)}{end or ""}</div>'
        left = (state["total"] - E[-1][0]) * sum(e[6] for e in E) / len(E)
        note = f"{_clock(time.time() - start)}{end}" if end is not None else f"epoch {E[-1][0]} of {state['total']}, about {_clock(left)} left"
        more = f"<details><summary>all {len(E)} epochs</summary>{table(E)}</details>" if end is not None and len(E) > tail else ""
        return f'<div class="two"><div>{_curves(E, state["total"])}</div><div>{table(E[-tail:])}</div></div><div class="s">{note}</div>{more}'

    def seen(lines):
        found = [m for m in map(EPOCH.match, lines) if m]
        state["epochs"] = [(int(m[1]), int(m[2]), *(float(m[k]) for k in range(3, 8))) for m in found]
        state["total"] = int(found[-1][2]) if found else 1
        state["last"] = lines[-1] if lines else ""
        screen.draw(body)

    code, lines = _run(command, seen)
    seen(lines)
    screen.draw(lambda: body(_end(code)) + _failed(code, lines), force=True)
    return code


def lines(text, title=None):
    """Text that is already there, in the look of log."""
    display(_html((f'<pre class="m">{escape(title)}</pre>' if title else "") + f'<div class="box"><pre>{_color(text)}</pre></div>'))


def notes(rows):
    """(line, remark) pairs, the remark next to its line."""
    display(_html("".join(f'<div class="n"><code>{_color(a)}</code><span class="m">{escape(b)}</span></div>' for a, b in rows)))


def panes(texts):
    """Several logs next to each other, as {title: text}."""
    display(_html('<div class="two">' + "".join(f'<div><span class="m">{escape(k)}</span><div class="box"><pre>{_color(v)}</pre></div></div>' for k, v in texts.items()) + "</div>"))


def table(rows, total=False):
    """A list of dicts as a plain table. With total the last row is set apart as the sum."""
    cell = lambda v: _color(_number(v) if isinstance(v, int) else str(v))
    head = "".join(f"<th>{escape(str(k))}</th>" for k in rows[0])
    out = "".join(f'<tr{" class=sum" if total and r is rows[-1] else ""}>' + "".join(f"<td>{cell(v)}</td>" for v in r.values()) + "</tr>" for r in rows)
    display(_html(f'<table class="j"><thead><tr>{head}</tr></thead><tbody>{out}</tbody></table>'))


def heading(text):
    display(_html(f"<h4>{escape(text)}</h4>"))


def check(ok, name, detail=""):
    display(_html(f'<div><b class="{"a" if ok else "w"}">{"✔" if ok else "✘"}</b>&ensp;{escape(name)}&emsp;<span class="m">{escape(detail)}</span></div>'))
