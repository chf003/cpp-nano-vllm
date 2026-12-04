#include <metal_stdlib>
using namespace metal;

// Conjugate gradient is used to solve linear system Ax = y
// by solving optimization problem min L(x) = 1/2 x^T Ax - yx
// min(L) <=> gradiant L = 0 <=> Ax-y = 0
// min(L) = solution of Ax=y

// gradient descent(GS): x' = x - lr*(Ax-b)
// can revert the optimization previous steps done
// could have problem in converge

// Conjugate gradient(CG): construct descent directions that are conjugate
// conjugate: di^T A dj = 0 each step minimize the L in direction_i
// can solve in at most n steps.
// 1. residual r0 = y - Ax0
// 2. direction p0 = r0
// 3. x1 = x0 + ⍺0 p0
// 4. r1 = r0 - ⍺0 A p0
// 5. p1 = r1 + β*p0
// The construction satisfies ri^T rj = 0; pi^T A pj = 0;
