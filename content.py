"""Build repository text from the GH Archive event stream."""

import argparse
from archive_text import corpus

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    args = p.parse_args()
    print(corpus(args.dataset))
