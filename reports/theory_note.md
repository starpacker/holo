# Theory note (Phase D): replacement for the "irreducible lower bound" claim

Status: draft for author review. No numerical result in this note is new; all numbers cited live in results/ and reports/audit.md.

## D1. What can and cannot be claimed about forward-model error

Let f be the true electromagnetic map (6x6 binary geometry -> response vector), fhat the learned forward model,
s a binary geometry and y the target response. The old manuscript text called the surrogate error an
"irreducible lower bound" on the cycle error. That statement is not valid: the surrogate error at one geometry says nothing
about the best achievable physical error over all geometries, and a better search can lower the physical error below
any surrogate-derived value.

What does hold, at the designed geometry s*, for any norm:

    || f(s*) - y ||  <=  || fhat(s*) - y ||  +  || f(s*) - fhat(s*) ||        (triangle inequality)

The first term is the error the design procedure can see and minimise. The second term is the forward-model error at s*.
It is not controlled by optimising the first term, and optimisation against fhat tends to select geometries where
fhat is over-optimistic (selection bias / exploitation of model error). Uncertainty-aware design (ensemble variance,
UGR) targets the second term. This inequality is a bound on the physical error of one design, not a lower bound on
what any design can reach.

Conditional extension (stated as conditional, not as a result): if f is L-Lipschitz in a relaxed continuous input and
the design is a relaxed solution s~ rounded to s*, then ||f(s*) - f(s~)|| <= L ||s* - s~||, which gives a discretisation
term that SHA is intended to shrink. The Lipschitz constant of f is not measured here. The claim is therefore motivating
only, and the manuscript must not present it as a verified bound.

## D2. Reciprocity / Jones-matrix statement

The dataset stores the co-polarised phase of B^T T A for 10 linear polarisation angles per wavelength (see audit item on
the response schema). The earlier text claimed that only a symmetric Jones response is accessible and that this limits the
design space by reciprocity. That claim has not been verified against a complete Jones matrix from the solver. Required
restatement: "The response vector encodes the phase of one polarisation-projected transmission coefficient per angle.
Whether the underlying Jones matrix is symmetric depends on the geometry and the incidence conventions and was not
tested here." No reciprocity-based limit may be stated in the manuscript.

## D3. What this implies for the paper

1. Replace the lower-bound sentence with the triangle inequality and name the second term as the quantity SCID tries to control.
2. Do not describe the Lipschitz argument as proven.
3. Remove the reciprocity-based restriction, or mark it as untested.
