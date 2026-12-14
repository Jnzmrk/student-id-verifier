"""Command-line use: python cli.py FRONT_IMAGE BACK_IMAGE"""
import json
import sys

from verifier import verify

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python cli.py FRONT_IMAGE BACK_IMAGE")
    print(json.dumps(verify(sys.argv[1], sys.argv[2]), indent=2))
