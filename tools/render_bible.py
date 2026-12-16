#!/usr/bin/env python3
# Usage: python3 tools/render_bible.py
# Renders docs/bible/*.md to review/bible/*.html (README becomes index.html) for the preview link.
# Serve review/bible/ with any static file server to read it in a browser.
import html
import pathlib
import re

import markdown

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "docs" / "bible"
OUT = ROOT / "review" / "bible"

CSS = """
:root { color-scheme: light; }
* { box-sizing: border-box; }
body { margin: 0; background: #f6f1e7; color: #1d1b18; font: 17px/1.6 Georgia, 'Times New Roman', serif; }
header { background: #1f2a44; color: #f6f1e7; padding: 14px 20px; }
header a { color: #f6f1e7; text-decoration: none; font-weight: bold; letter-spacing: .04em; }
nav { background: #e9e1d0; padding: 10px 20px; font: 14px/1.9 system-ui, sans-serif; border-bottom: 1px solid #cfc4ac; }
nav a { color: #1f2a44; margin-right: 14px; white-space: nowrap; text-decoration: none; }
nav a.here { font-weight: bold; text-decoration: underline; }
main { max-width: 860px; margin: 0 auto; padding: 8px 20px 60px; }
h1 { font-size: 1.9em; line-height: 1.2; margin: 1em 0 .4em; }
h2 { font-size: 1.4em; margin: 1.8em 0 .5em; padding-top: .4em; border-top: 2px solid #b5392a; }
h3 { font-size: 1.15em; margin: 1.5em 0 .4em; }
a { color: #8d2a1f; }
code { background: #e9e1d0; padding: 1px 5px; border-radius: 3px; font-size: .9em; }
.tw { overflow-x: auto; margin: 1em 0; }
table { border-collapse: collapse; font: 15px/1.45 system-ui, sans-serif; min-width: 100%; }
th, td { border: 1px solid #cfc4ac; padding: 7px 10px; text-align: left; vertical-align: top; }
th { background: #e9e1d0; }
.settled { background: #dfe8d8; border-left: 5px solid #4b7a3a; }
.draft { background: #f3e3c4; border-left: 5px solid #b5892a; }
.tag { display: block; padding: 8px 12px; margin: 1.6em 0 .6em; font: bold 14px system-ui, sans-serif; }
footer { display: flex; justify-content: space-between; margin-top: 3em; font: 15px system-ui, sans-serif; }
@media (max-width: 520px) {
  main { padding: 8px 14px 60px; }
  table { font-size: 13px; }
  th, td { padding: 5px 6px; }
}
"""


def title_of(text):
    match = re.search(r"^# (.+)$", text, re.M)
    return match.group(1).strip() if match else "Horimono"


def out_name(path):
    return "index.html" if path.name == "README.md" else path.stem + ".html"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    files = [SRC / "README.md"] + sorted(p for p in SRC.glob("*.md") if p.name != "README.md")
    titles = {p: title_of(p.read_text(encoding="utf-8")) for p in files}

    for index, path in enumerate(files):
        body = markdown.markdown(
            path.read_text(encoding="utf-8"),
            extensions=["tables", "sane_lists", "toc"],
        )
        body = re.sub(r'href="README\.md"', 'href="index.html"', body)
        body = re.sub(r'href="([\w-]+)\.md"', r'href="\1.html"', body)
        body = body.replace("<table>", '<div class="tw"><table>').replace("</table>", "</table></div>")
        body = body.replace(
            "<p>Everything below this line is draft.</p>",
            '<p class="tag draft">Everything below this line is draft: written by Claude, not yet reviewed by Zach.</p>',
        )
        body = body.replace(
            "<p>Everything below this line is Claude's call or a draft.</p>",
            '<p class="tag draft">Everything below this line is Claude\'s call or a draft.</p>',
        )
        nav = " ".join(
            '<a class="{}" href="{}">{}</a>'.format(
                "here" if p == path else "", out_name(p), html.escape("Start" if p.name == "README.md" else titles[p])
            )
            for p in files
        )
        prev_link = (
            '<a href="{}">&larr; {}</a>'.format(out_name(files[index - 1]), html.escape(titles[files[index - 1]]))
            if index > 0
            else "<span></span>"
        )
        next_link = (
            '<a href="{}">{} &rarr;</a>'.format(out_name(files[index + 1]), html.escape(titles[files[index + 1]]))
            if index + 1 < len(files)
            else "<span></span>"
        )
        page = (
            "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width, initial-scale=1'>"
            "<title>{}</title><style>{}</style></head><body>"
            "<header><a href='index.html'>HORIMONO &middot; Game Bible</a></header>"
            "<nav>{}</nav><main>{}<footer>{}{}</footer></main></body></html>"
        ).format(html.escape(titles[path]), CSS, nav, body, prev_link, next_link)
        (OUT / out_name(path)).write_text(page, encoding="utf-8")
        print("wrote", OUT / out_name(path))


if __name__ == "__main__":
    main()
