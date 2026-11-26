import os
import random
import re
import sys

DAMPING = 0.85
SAMPLES = 10000


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python pagerank.py corpus")
    corpus = crawl(sys.argv[1])
    ranks = sample_pagerank(corpus, DAMPING, SAMPLES)
    print(f"PageRank Results from Sampling (n = {SAMPLES})")
    for page in sorted(ranks):
        print(f"  {page}: {ranks[page]:.4f}")
    ranks = iterate_pagerank(corpus, DAMPING)
    print(f"PageRank Results from Iteration")
    for page in sorted(ranks):
        print(f"  {page}: {ranks[page]:.4f}")


def crawl(directory):
    """
    Parse a directory of HTML pages and check for links to other pages.
    Return a dictionary where each key is a page, and values are
    a list of all other pages in the corpus that are linked to by the page.
    """
    pages = dict()

    # Extract all links from HTML files
    for filename in os.listdir(directory):
        if not filename.endswith(".html"):
            continue
        with open(os.path.join(directory, filename)) as f:
            contents = f.read()
            links = re.findall(r"<a\s+(?:[^>]*?)href=\"([^\"]*)\"", contents)
            pages[filename] = set(links) - {filename}

    # Only include links to other pages in the corpus
    for filename in pages:
        pages[filename] = set(
            link for link in pages[filename]
            if link in pages
        )

    return pages


def transition_model(corpus, page, damping_factor):
    """
    Return a probability distribution over which page to visit next,
    given the current page.
    """
    n = len(corpus)
    links = corpus[page]

    # A page with no links is treated as linking to every page
    if not links:
        links = set(corpus.keys())

    # Every page gets the "random jump" share: (1 - d) / N
    distribution = {p: (1 - damping_factor) / n for p in corpus}

    # Linked pages share the "follow a link" probability: d / numlinks
    for link in links:
        distribution[link] += damping_factor / len(links)

    return distribution


def sample_pagerank(corpus, damping_factor, n):
    """
    Estimate PageRank by sampling n pages from the Markov chain.
    """
    counts = {p: 0 for p in corpus}

    # First sample: a page chosen at random
    page = random.choice(list(corpus.keys()))
    counts[page] += 1

    # Remaining samples: follow the transition model from the previous sample
    for _ in range(n - 1):
        model = transition_model(corpus, page, damping_factor)
        page = random.choices(list(model.keys()),
                              weights=list(model.values()))[0]
        counts[page] += 1

    return {p: counts[p] / n for p in counts}


def iterate_pagerank(corpus, damping_factor):
    """
    Compute PageRank by iterating the formula until values change
    by no more than 0.001.
    """
    n = len(corpus)
    ranks = {p: 1 / n for p in corpus}

    while True:
        new_ranks = {}
        for p in corpus:
            total = 0
            for i in corpus:
                if not corpus[i]:
                    # No links: counts as linking to every page (incl. itself)
                    total += ranks[i] / n
                elif p in corpus[i]:
                    total += ranks[i] / len(corpus[i])
            new_ranks[p] = (1 - damping_factor) / n + damping_factor * total

        converged = all(abs(new_ranks[p] - ranks[p]) <= 0.001 for p in corpus)
        ranks = new_ranks
        if converged:
            return ranks


if __name__ == "__main__":
    main()
