#!/bin/sh
# Demo: read-only review proposes, manual gate flips to write, second review applies.
set -e
PY="${PY:-python3}"
S="${STATE:-state-demo}"
$PY -m kestrel init --state "$S" --force
$PY -m kestrel paper --state "$S"
$PY -m kestrel review --state "$S"
$PY -m kestrel mode write --state "$S"
$PY -m kestrel review --state "$S"
$PY -m kestrel advance --state "$S" --bars 30
$PY -m kestrel memory --state "$S" --settle
$PY -m kestrel status --state "$S" | head -20
