"""Render the canonical Markdown report with local media for the offline copy."""

import json
import re
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

import markdown


def render_markdown(source, root, assets, copy_asset, archive_links):
    videos = json.loads((root / "docs/anymimic/github-videos.json").read_text())[
        "videos"
    ]
    video_sources = {v["url"]: root / p for p, v in videos.items()}
    text = source.read_text()
    text = re.sub(r"^# Full Mimic report\s*", "", text, count=1)
    # GitHub renders attachment URLs as players. Provide local players offline.
    text = re.sub(
        r"^(https://github\.com/user-attachments/assets/[^\s]+)$",
        r'<video controls preload="metadata" src="\1"></video>',
        text,
        flags=re.M,
    )

    def target(value):
        if value in video_sources:
            path = video_sources[value]
            suffix = ""
        else:
            url = urlsplit(value)
            if url.scheme or not url.path:
                return value
            path = (source.parent / unquote(url.path)).resolve()
            suffix = "#" + url.fragment if url.fragment else ""
        if path == root / "README.md":
            return "index.html" + suffix
        if not path.is_file():
            raise FileNotFoundError(f"Report reference: {value}")
        name = assets.get(path.resolve())
        if name is None:
            name = copy_asset(path, "source/" + path.relative_to(root).as_posix())
        # Downloads of Markdown/JSON do not have HTML section anchors.
        return name + (suffix if Path(name).suffix == ".html" else "")

    class LocalMedia(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=False)
            self.parts = []

        def handle_starttag(self, tag, attrs):
            attrs = [
                (k, target(v) if k in {"href", "src", "poster"} else v)
                for k, v in attrs
            ]
            self.parts.append(
                "<"
                + tag
                + "".join(
                    " " + k if v is None else f' {k}="{escape(v, quote=True)}"'
                    for k, v in attrs
                )
                + ">"
            )

        def handle_startendtag(self, tag, attrs):
            self.handle_starttag(tag, attrs)

        def handle_endtag(self, tag):
            self.parts.append(f"</{tag}>")

        def handle_data(self, data):
            self.parts.append(data)

        def handle_entityref(self, name):
            self.parts.append(f"&{name};")

        def handle_charref(self, name):
            self.parts.append(f"&#{name};")

    text = text.replace("<details>", '<details markdown="1">')
    parser = LocalMedia()
    parser.feed(
        markdown.markdown(
            text, extensions=["tables", "fenced_code", "toc", "md_in_html"]
        )
    )
    body = "".join(parser.parts)
    # Keep the existing report's section spacing and navigation styling.
    pieces = re.split(r'(<h2 id="[^"]+">.*?</h2>)', body)
    output = [pieces[0]]
    for i in range(1, len(pieces), 2):
        output.append("<section>" + pieces[i] + pieces[i + 1] + "</section>")
    output.append(
        "<details><summary>Offline evidence archive</summary>"
        + archive_links
        + "</details>"
    )
    return "\n".join(output)
