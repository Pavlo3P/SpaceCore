# ADR-009: Metric adjoint

## Status

Accepted

## Context

Non-Euclidean inner products make the Euclidean coordinate adjoint insufficient. This ADR records the release-gating rule for correct adjoints.

## Current design

Spaces expose Riesz maps through their `InnerProduct` geometry. Matrix-backed `DenseLinOp`, `SparseLinOp`, and `DiagonalLinOp` first compute the Euclidean coordinate adjoint and then adapt it to the declared domain and codomain geometry. The formula is:

```text
A^sharp = R_X^{-1} A^dagger R_Y
```

Expanding `<Ax,y>_Y = <x,A^sharp y>_X` gives `A^dagger R_Y = R_X A^sharp`; this is the Gram-coordinate extension of Trefethen & Bau, *Numerical Linear Algebra*, Lecture 2, pp. 11–12. Here `A : X -> Y`, `A^dagger` is the Euclidean conjugate coordinate adjoint, and `A^sharp` is the metric adjoint. Fast paths exist for Euclidean and weighted diagonal geometries. General metric paths require usable Riesz maps. `InnerProduct.validate_for(space)` validates geometry storage such as weighted metrics.

## Decision

| Action | Metric implementation | Euclidean implementation |
|---|---|---|
| Scalar subclass hook | `_rapply_core` | `_euclidean_rapply_core` |
| Batch subclass hook | `_rvapply_core` | `_euclidean_rvapply_core` |
| Scalar callback | `rapply` | `euclidean_rapply` |
| Batch callback | `rvapply` | `euclidean_rvapply` |

Choose at most one implementation per row. With a Euclidean callback, pass
`None` for the corresponding metric callback. Without a scalar implementation,
scalar adjoint use raises `NotImplementedError`. Without a batch implementation,
SpaceCore vectorizes the resolved scalar adjoint.

The base cores adapt Euclidean actions to the current spaces once. Metric
actions pass through unchanged. Adjoint views, composites and solvers all use
these same cores. Matrix-free conversion and pytree reconstruction carry the
original callbacks so no closure retains a previous geometry.

## Rationale

The adjoint identity must hold for the declared spaces. Riesz maps are the architectural boundary between coordinate storage and mathematical geometry.

## Alternatives considered

Using only type guards for Euclidean concrete spaces was rejected because custom spaces and weighted geometries need the same mathematical rule. Always Riesz-wrapping matrix-free `rapply` was rejected because it would double-wrap correct true adjoints and break user-supplied non-coordinate implementations.

## Consequences

Coordinate-backed operators must reject non-Euclidean spaces without Riesz maps. Matrix-free docs and tests must distinguish true adjoints from coordinate adjoints. Batched metric adjoints should use batched Riesz maps when possible and may fall back to vectorized scalar adjoints with a warning. See [ADR-004](004_inner_product_and_geometry.md) and [ADR-007](007_linop_contract.md).

## Contributor invariants

- Matrix-backed adjoints use `R_X^{-1} A^dagger R_Y`.
- `MatrixFreeLinOp(..., rapply=...)` receives a true metric adjoint and must not be automatically Riesz-wrapped.
- `from_coordinate_adjoint` and `euclidean_adjoint=True` remain compatible ways to supply coordinate actions.
- `validate_for` and Riesz-map availability must be checked before accepting non-Euclidean coordinate-backed operators.
