"""One route request in a private runtime home. The parent owns the benchmark lock."""
from argparse import Namespace
import asyncio
import json
from pathlib import Path
import sys

from .route import run


if __name__ == "__main__":
    args = Namespace(**json.loads(sys.argv[1]))
    args.out = Path(args.out)
    asyncio.run(run(args))
