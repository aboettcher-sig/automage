"""One application per worker process; invoked by the CLI or Python API."""
from .run_pipeline import main

main()
