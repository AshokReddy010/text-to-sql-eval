# Changelog

## 1.1.0 (23 December 2026)

- Python 3.11 or later (3.10 reached end of life in October 2026); code modernised for 3.11.
- Licence metadata as an SPDX expression, which setuptools requires from February 2027.
- Dependency audits with pip-audit, CodeQL static analysis and weekly Dependabot updates; a security policy.
- CI and the daily evaluation on current versions of the GitHub Actions they use.

## 1.0.0 (18 October 2026)

First release.

- A reproducible retail warehouse in DuckDB with the traps real warehouses have, and 50 business questions with
  hand-written gold queries and a glossary.
- Answers scored by result, not by query text, with order-sensitive questions checked in order.
- Two prompt variants (schema only, and with business context) to measure what context is worth.
- Providers: OpenAI-compatible endpoints, Anthropic, Groq and GitHub Models; a daily, resumable evaluation that
  commits its results and a live leaderboard.
