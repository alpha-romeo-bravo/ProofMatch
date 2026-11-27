"""Seed the catalog: ``python -m proofmatch.seed [--url DATABASE_URL]``.

Idempotent: rows that already exist are left alone, so a second run inserts nothing.
"""

import argparse
import asyncio
import sys
from collections.abc import Sequence

from sqlalchemy.ext.asyncio import create_async_engine

from proofmatch.config.settings import get_settings
from proofmatch.seed.generator import DEFAULT_SEED, generate_catalog
from proofmatch.seed.loader import load_catalog

_CONNECT_TIMEOUT_S = 10


async def _seed(url: str, seed: int) -> None:
    catalog = generate_catalog(seed)
    engine = create_async_engine(url, connect_args={"timeout": _CONNECT_TIMEOUT_S})
    try:
        counts = await load_catalog(engine, catalog)
    finally:
        await engine.dispose()
    print(f"catalog version {catalog.version} (seed {catalog.seed})")
    print(f"partners inserted:  {counts.partners} of {len(catalog.partners)}")
    print(f"products inserted:  {counts.products} of {len(catalog.products)}")
    print(f"versions inserted:  {counts.versions} of {len(catalog.products)}")
    total_documents = sum(len(product.documents) for product in catalog.products)
    print(f"documents inserted: {counts.documents} of {total_documents}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m proofmatch.seed", description=__doc__)
    parser.add_argument("--url", help="database URL; defaults to DATABASE_URL from the settings")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="generator seed")
    arguments = parser.parse_args(argv)
    url = arguments.url or get_settings().database_url
    asyncio.run(_seed(url, arguments.seed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
