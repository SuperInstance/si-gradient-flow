# si-gradient-flow

> **Proof of Concept:** Gradient flows on agent state spaces with conservation constraints — projection onto the γ + η = C manifold after each step.

## The Insight

Gradient flow dx/dt = −∇f(x) is the continuous limit of gradient descent. For agent fleets:
- **Position** = current budget allocation
- **Gradient** = direction of steepest cost reduction
- **Constraint** = Σxᵢ = C (total budget conserved)
- **Projection** = redistribute error after each step

We implement 4 optimization methods:
| Method | Speed | Stability | Use Case |
|--------|-------|-----------|----------|
| Vanilla GD | Slow | Stable | Baseline |
| Momentum | Fast | May overshoot | Smooth landscapes |
| Nesterov | Fastest | Good | Well-conditioned |
| Line Search | Adaptive | Most stable | Unknown landscapes |

## What This Proves

1. **Constraint projection works**: After each step, redistribute error → Σxᵢ = C restored
2. **Momentum ≥ vanilla**: Heavy ball method converges at least as fast
3. **Line search adapts**: Backtracking finds appropriate step size
4. **Rosenbrock converges**: Even pathological functions improve
5. **Fleet optimization works**: Multiple agents optimize simultaneously

## Usage

```rust
use si_gradient_flow::*;

// Vanilla gradient descent
let mut gd = GradientDescent::new(vec![5.0, 5.0], 0.1);
let result = gd.optimize(&quadratic_grad, &quadratic, 200, OptMethod::Vanilla);

// Constrained (Σxᵢ = C)
let mut gd = GradientDescent::constrained(vec![8.0, 2.0], 0.01, 10.0);
let result = gd.optimize(&quadratic_grad, &quadratic, 500, OptMethod::Vanilla);
assert!(result.max_constraint_error() < 1.0);

// With momentum
let result = gd.optimize(&quadratic_grad, &quadratic, 100, OptMethod::Momentum(0.9));

// Fleet optimization
let fleet = FleetGradientFlow::new(vec![
    GradientDescent::constrained(vec![8.0, 2.0], 0.01, 10.0),
    GradientDescent::constrained(vec![1.0, 9.0], 0.01, 10.0),
]);
```

## Modules

- Potential functions: `quadratic`, `rosenbrock`, `rastrigin` (with gradients)
- `GradientDescent` — single agent optimizer with 4 methods
- `project_onto_constraint()` — redistribute to satisfy Σxᵢ = C
- `OptMethod` — Vanilla, Momentum(β), Nesterov(β), LineSearch
- `FlowResult` — trajectory, values, constraint error history
- `FleetGradientFlow` — multi-agent simultaneous optimization

## Connection to Conservation Law

The conservation constraint is enforced by **projection onto the constraint manifold**:
1. Take a gradient step (may violate Σxᵢ = C)
2. Compute error ε = C − Σxᵢ
3. Distribute ε equally across all dimensions
4. Result: back on the manifold

This is equivalent to **Riemannian gradient descent** on the submanifold {x : Σxᵢ = C}. The constraint manifold is a hyperplane — projection is a simple translation along the normal.

## Tests: 18

Covers: quadratic/Rosenbrock/Rastrigin functions and gradients, vanilla GD convergence, constraint projection, constrained optimization, momentum vs vanilla, Nesterov convergence, line search, trajectory recording, Rosenbrock improvement, fleet flow, convergence check, constraint error tracking, value decrease, multi-dimensional, constrained fleet.

## License

MIT
