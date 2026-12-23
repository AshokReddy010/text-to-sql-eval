# Security

SQL Bench is a portfolio project that works on public data; it holds no personal or customer data.

## Reporting a problem

Please report a vulnerability privately through GitHub's
[security advisory form](https://github.com/AshokReddy010/text-to-sql-eval/security/advisories/new) rather than in a public
issue. I aim to reply within a week.

## What is in place

- **Supply chain:** `pip-audit` on every pull request and every week ([security.yml](.github/workflows/security.yml)),
  CodeQL static analysis, and weekly Dependabot updates that must pass the full test suite before merging.
- **Secrets:** none in the repository. Workflows get only the permissions they need, declared per workflow.
