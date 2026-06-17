"""Download sklearn documentation pages and save as plain text."""

import re
from pathlib import Path

import requests
from bs4 import BeautifulSoup

URLS = [
    "https://scikit-learn.org/stable/modules/cross_validation.html",
    "https://scikit-learn.org/stable/modules/ensemble.html",
    "https://scikit-learn.org/stable/modules/preprocessing.html",
    "https://scikit-learn.org/stable/modules/feature_selection.html",
    "https://scikit-learn.org/stable/modules/model_evaluation.html",
]

OUT_DIR = Path(__file__).parents[2] / "data" / "docs"


def extract_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")

    main = soup.find("div", role="main") or soup.find("main") or soup.body

    for tag in main.find_all(["nav", "footer", "aside", "header"]):
        tag.decompose()
    for tag in main.find_all(class_=re.compile(r"sidebar|toc|breadcrumb|prev-next|footer")):
        tag.decompose()

    text = main.get_text(separator="\n", strip=True)
    # Collapse runs of blank lines
    return re.sub(r"\n{3,}", "\n\n", text)


def ingest(urls: list[str], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = "Mozilla/5.0 (educational scraper)"

    for url in urls:
        name = url.rstrip("/").rsplit("/", 1)[-1].replace(".html", "")
        out_path = out_dir / f"{name}.txt"

        print(f"Descargando {url} ...", end=" ", flush=True)
        response = session.get(url, timeout=30)
        response.raise_for_status()

        text = extract_text(response.text)
        out_path.write_text(text, encoding="utf-8")
        print(f"guardado en {out_path} ({len(text):,} chars)")


if __name__ == "__main__":
    ingest(URLS, OUT_DIR)
