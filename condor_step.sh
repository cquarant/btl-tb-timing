#!/bin/bash
# one step of run_pipeline.py on a batch node
cd "$(dirname "$(readlink -f "$0")")"
exec python3 -u run_pipeline.py "$@"
