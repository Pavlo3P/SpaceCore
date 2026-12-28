# ADR-024: Elements and space trees

## Status

Accepted

## Context

Up to 0.5.1 a member of a space was a raw backend value. Three optional wrapper
classes existed beside it: `DenseElement`, `LowRankElement` and `TreeElement`.
Every public method had to accept both forms, membership was re-checked on each
call, and product spaces kept their structure in machinery that atomic spaces
did not have.

## Current design

`Element(space, payload)` is the only element class. It holds its space and the
data as the space stores it. Arithmetic on elements calls the space.

Every space owns a `SpaceTree`: its leaf spaces and how they nest. An atomic
space is a tree with one leaf, itself. `TreeSpace(structure)` is built from a
Python tree of spaces.

`checked_method` is the one place where wrapping happens. On the way in it tests
that each argument is an element of the expected space and passes the payload to
the core as stored. On the way out it wraps the result, and checks its membership
unless the method declares the result needs no check, as `zeros`, `unit`, `add`
and `scale` do. At check level `none` only the unwrap and the wrap run.

## Decision

1. Public methods of spaces, operators, functionals and solvers take and return
   elements. Cores take and return payloads.
2. `X.element(data)` checks membership once. A public method tests ownership of
   its inputs and membership of its outputs.
3. The space holds every operation. An element only refers to them.
4. The wrapper passes the stored representation to the core unchanged. A
   factored Hermitian member stays `Factors(U, d)` and its membership is checked
   on the factors. `HermitianSpace.densify` forms the matrix on request. Two
   cores form dense data on their own: the sum of a factored and a dense member
   is dense, and the pairing of two factored members uses dense temporaries once
   their columns together reach the matrix size. An operation without a factored
   formula (coordinates, spectrum, Jordan product) raises `CapabilityError`.
5. A batch is an element of `X.stacked(N)`. Batched arguments of one call belong
   to one stack.
6. Scalars, flat coordinates, covectors and members of `RealField` stay backend
   values.

## Rationale

One element class and one seam replace the code paths that handled raw and
wrapped members side by side. Checking membership at construction and on results
means a chain of operations does not re-check the same data. Giving atomic
spaces a one-leaf tree lets product and atomic spaces share the same structural
code. Keeping factors intact is what makes low-rank methods worth having: an
implicit conversion to a dense matrix at the seam would cost a matrix of the
full dimension on every call.

## Alternatives considered

- Keep raw values and optional wrappers. Rejected: two element systems.
- A validation flag on the element. Rejected: membership is a fact about the
  call that built the element, and a field would have to be kept true by every
  operation.
- Normalize the representation at the seam, so that cores always see one form.
  Rejected: it densifies low-rank members.

## Consequences

- The API breaks for every caller that passed raw arrays.
- A space subclass implements cores only: `_zeros_core`, `_add_core`, and so on.
- Per-call overhead at check level `none` is one unwrap and one wrap.
