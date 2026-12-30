# Accuracy

A kernel can be fast, tidy and wrong. bloodtorch compares each one with references that share no code with it.

## The references

| Reference | What it is | Where the values are |
|---|---|---|
| PyTorch | The library that the names come from | `fixtures/ops/` |
| PyTorch gradients | Analytic gradients of those operations, also checked by central differences | `fixtures/grads/` |
| PyTorch tiny models | Two-layer random Llama and Qwen2 models at every probe point | `fixtures/tiny/` |
| Lean | An executable model of the operations, with proofs about their structure | `fixtures/lean/` |

The files are committed with their digests. CI computes them again and compares.

## The tolerance

One operation may differ from a reference by at most 0.00001, on inputs between -1 and 1 and with at most 64 terms in a reduction. An analytic gradient may differ from PyTorch by the same amount, and from central differences by a relative 0.01. [`fixtures/tolerances.json`](../../fixtures/tolerances.json) lists every tolerance with its reason.

Equal bits are not the goal, because the libraries use different code for `exp`, `sin` and `cos`. Within bloodtorch, results are the same on each run, and [RFC-0004](../../docs/rfcs/RFC-0004-numerical-contract-and-kernels.md) fixes the order of every sum.

## Two locks

- **A change edits a kernel or its reference, never both.** Otherwise a wrong kernel could bring its own wrong expected values. CI checks this with the script of the base branch.
- **A missing comparison is listed.** `fixtures/pending.json` names the cases that wait for an operation. An entry that is no longer needed is an error.

## What the proofs say

The Lean model has theorems about indices: a valid view never reads outside its buffer, broadcasting does not depend on the order, and attention never looks at a later token. They are about the model. They do not bound rounding errors, and they are not about the Blood code. [The Lean specification](../../spec/README.md) lists them.
