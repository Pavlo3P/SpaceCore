# ADR-006: Current batching model

## Status

Accepted. Amended for native vector spaces and block eigensolvers.

## Context

Batching is current SpaceCore behavior. It must be documented before 0.4.0 tests are generated so contributors do not accidentally remove or misstate it.

## Current design

A space describes one mathematical element. For a vector space `X`, a block of `k` members is a single element of `X.stacked(k)`. Dense members acquire a leading axis of length `k`. A product keeps its tree, and a registered native element keeps its type and acquires that axis on every array leaf. The operator keeps its original domain and codomain.

For an operator from `X` to `Y`, `vapply` maps `X.stacked(k)` to `Y.stacked(k)`. The metric adjoint `rvapply` reverses the endpoints. The defaults map a single action over the leading axis with `ops.vmap`. Dense, sparse, diagonal, algebraic and block operators can supply their own batched cores. Functionals expose `vvalue` and, when they supply a gradient, `vgrad`.

A stack of inner-product space members uses the sum of their inner products. Its Riesz map acts on each copy. LOBPCG accepts its starting Ritz vectors as one block in this representation and applies the operator and preconditioner with `vapply`.

## Decision

Batching stays as explicit vectorized methods (`vapply`, `rvapply`, `vvalue`, `vgrad`) and space batch helpers. `apply` and `rapply` remain single-element methods.

## Rationale

This preserves the mathematical meaning of a space while supporting efficient backend vectorization and specialized dense/product fast paths.

## Alternatives considered

Removing batching was rejected because current operators, tests, and materialization paths rely on it. Treating every leading axis as implicit batching in `apply` was rejected because it blurs single-element membership and makes product/pytree structure ambiguous.

## Consequences

0.4.0 tests must cover leading-axis validation, product-structured batches, backend fallback loops, native backend vectorization, metric `rvapply`, and consistency between single and batched methods. Known limitations include a leading-axis-only convention, backend-dependent performance, and fallback warnings where NumPy-style loops are used.

## Contributor invariants

- `apply` and `rapply` are single-element contracts.
- `vapply` and `rvapply` own batched LinOp behavior.
- Each native leaf has the same leading copy count. Batch validation applies the base space’s membership rules to the copies, including trailing shape, backend, dtype and product structure where these are defined.
- Backend context conversion must preserve batched behavior and not bypass metric adjoints.
