"""Download sample arXiv AI papers into data/gen_ai with timeouts."""

import logging
from pathlib import Path

import httpx

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

PAPERS = [
    ("Attention Is All You Need", "https://arxiv.org/pdf/1706.03762"),
    ("BERT- Pre-training of Deep Bidirectional Transformers for Language Understanding", "https://arxiv.org/pdf/1810.04805"),
    ("Chain-of-Thought Prompting Elicits Reasoning in Large Language Models", "https://arxiv.org/pdf/2201.11903"),
    ("Denoising Diffusion Probabilistic Models", "https://arxiv.org/pdf/2006.11239"),
    ("Instruction Tuning for Large Language Models- A Survey", "https://arxiv.org/pdf/2308.10792"),
    ("Llama 2- Open Foundation and Fine-Tuned Chat Models", "https://arxiv.org/pdf/2307.09288"),
]


def download_papers(output_dir: Path) -> None:
    """Download sample PDFs if they do not already exist."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=60.0, follow_redirects=True) as client:
        for title, url in PAPERS:
            target = output_dir / f"{title}.pdf"
            if target.exists():
                logger.info("Skipping existing file: %s", target.name)
                continue
            logger.info("Downloading %s...", title)
            response = client.get(url)
            response.raise_for_status()
            target.write_bytes(response.content)
            logger.info("Saved %s", target)


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parent.parent
    download_papers(repo_root / "data" / "gen_ai")
