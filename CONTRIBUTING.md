# Contributing to Argus

Issues and pull requests are welcome.

## Developer Certificate of Origin

Every commit must be signed off, certifying that you wrote the change or otherwise have the right to submit it under
the project's license, as set out in the [Developer Certificate of Origin](https://developercertificate.org/)
(version 1.1). Sign off with `git commit -s`, which adds a line with your name and e-mail address:

```
Signed-off-by: Jane Doe <jane.doe@example.com>
```

By contributing, you agree that your contribution is licensed under the [Apache License 2.0](LICENSE), the license
of this repository.

## Code from elsewhere

Do not copy code from other projects into Argus. If a change follows a paper or another project's design, say so in a
comment next to the code. Code under a copyleft or non-commercial license (GPL, LGPL, AGPL, CC BY-NC, ...) cannot be
accepted.

## Conventions

- Every source file starts with SPDX headers (after the shebang of a script):

  ```python
  # SPDX-FileCopyrightText: 2026 Valeo
  # SPDX-License-Identifier: Apache-2.0
  ```

- Run the tests before submitting: `pip install -r requirements.txt -r requirements-test.txt && pytest tests/`.
