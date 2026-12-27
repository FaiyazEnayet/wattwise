# Security Policy

WattWise is a study of household electricity use that reproduces real utility bills from interval meter data and asks which change is worth making, and what evidence would show that it saved money. Security
reports are welcome and taken seriously.

## Supported versions

| Version | Supported |
| :--- | :--- |
| 1.3.x (latest release) | Yes |
| Earlier releases | No |

Fixes land on the latest release line. If you are on an older version,
please upgrade before reporting, since the issue may already be fixed.

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub, not in a public
issue.

1. Go to the repository's **Security** tab:
   https://github.com/FaiyazEnayet/wattwise/security
2. Use the private vulnerability reporting option there to open a draft
   security advisory describing the issue.

If the private reporting option is not available to you, open a regular
issue that asks for a private channel, without including exploit details,
proof-of-concept code, or sensitive data in the issue itself.

A helpful report includes:

- The affected version or commit.
- What the issue is and what an attacker could do with it.
- Steps to reproduce, ideally with the smallest example that shows it.
- Any suggested fix, if you have one.

## What to expect

This is a small project maintained by one person, so response times are
best effort rather than guaranteed. Reports are read, confirmed issues
are fixed on the latest release line, and credit is given in the
advisory unless you ask otherwise. Please give a reasonable window to
ship a fix before disclosing publicly.

## Scope

In scope:

- Code in this repository, including the `src` package, example tariff configs, and the dashboard build.

Out of scope:

- Third-party dependencies, which should be reported to their own
  projects. A heads-up here is still welcome if WattWise pins or uses a
  dependency in a way that makes an upstream issue exploitable.
- The GitHub platform itself, including Actions runners and Pages
  hosting.
