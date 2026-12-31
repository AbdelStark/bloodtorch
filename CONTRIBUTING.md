# Contributing

Install the toolchain as [docs/development.md](docs/development.md) describes. [SPEC.md](SPEC.md) is the entry point to the design; if code and specification disagree, one of them has a defect, and your pull request states which.

## Before you open a pull request

Run from the repository root:

```sh
blood check
blood lint
blood test --release
uv run --directory tools python -m unittest discover tests
uv run --directory tools python fixtures.py
python3 tools/ci/policy.py
```

Then check that:

- The pull request resolves one issue and names the specification section it implements.
- Every new error variant and every invariant you rely on has a test. Tests of an invariant start with its identifier, such as `TEN-1`.
- Every `pub` item has a documentation comment.
- `CHANGELOG.md` has an entry if behavior, output bits, a schema, or a budget changed.

## What the policy gate checks

`tools/ci/policy.py` enforces rules that neither the compiler nor a test covers:

- `lib/package.blood` has `caps: []`, no `ffi`, and `regex` as its only dependency.
- `std.Unsafe` occurs in no Blood package.
- Modules under `lib/` use only the modules that [the architecture](docs/spec/01-architecture.md#modules-of-the-core) allows. A deliberate exception changes that document and the table in the script together.
- Library code does not print, exit, or call the host (`ERR-4`).
- Every top-level item is `pub` or `priv`, and every `pub` item in `lib/` has a documentation comment (`API-5`).
- No public function takes a mutable `TensorView` (`TEN-4`).
- Workflow actions are pinned by commit digest.
- Relative Markdown links and their anchors resolve.
- Some test expects each error variant (`TST-1`), and each invariant in [the index](docs/spec/03-data-model.md#invariant-index) has a test that is named after it (`TST-2`).

The same gate validates [the fixtures](docs/schemas/README.md#checking), and confirms that the compiler refuses [each program that must not compile](docs/development.md#programs-that-must-not-compile).

## Changing what a kernel computes

Kernels are judged by references they may not edit: the Lean specification in `spec/`, the goldens in `fixtures/`, and the scalar kernels in `lib/ops/reference/`. One pull request must not change both sides ([RFC-0017](docs/rfcs/RFC-0017-ci-gates-isolation-and-site.md#isolation-rules)). The `isolation` gate lists every offending path, runs the version of its script on the base branch, and has no override. A change of meaning takes two pull requests:

1. **Reference.** Change the specification, the goldens, and the reference kernel. List the cases that the current kernel now fails in `fixtures/pending.json`.
2. **Kernel.** Change the kernel until those cases pass, and delete their entries. A kernel change may remove entries of `fixtures/pending.json` but not add any.

A pull request that only makes a kernel faster is the second kind alone: its results must equal the reference in every bit.

Two more rules keep evidence separate from what it judges. A change to `fixtures/tolerances.json` contains nothing else except documentation, and shows the measurements behind the new value. A change of the toolchain pin touches no reference.

## Commits and reviews

Write a commit subject in the imperative that says what changes, and a body that says why when the reason is not obvious. Pull requests are squashed, so the title becomes the commit on `main`.

## License

Contributions are accepted under the terms of the project: [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at the user's option, without additional terms.
