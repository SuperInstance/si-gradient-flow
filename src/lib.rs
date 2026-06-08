//! Gradient flows on agent state spaces with conservation constraints.
//!
//! Gradient flow: dx/dt = -∇f(x), the continuous limit of gradient descent.
//! With constraint Σxᵢ = C, we project onto the constraint manifold after each step.

/// Potential functions and their gradients.
pub fn quadratic(x: &[f64]) -> f64 { x.iter().map(|xi| xi * xi).sum() }
pub fn quadratic_grad(x: &[f64]) -> Vec<f64> { x.iter().map(|xi| 2.0 * xi).collect() }

pub fn rosenbrock(x: &[f64]) -> f64 {
    let mut sum = 0.0;
    for i in 0..x.len().saturating_sub(1) {
        sum += (1.0 - x[i]).powi(2) + 100.0 * (x[i + 1] - x[i].powi(2)).powi(2);
    }
    sum
}
pub fn rosenbrock_grad(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let mut g = vec![0.0; n];
    for i in 0..n.saturating_sub(1) {
        g[i] += -2.0 * (1.0 - x[i]) - 400.0 * x[i] * (x[i + 1] - x[i].powi(2));
        g[i + 1] += 200.0 * (x[i + 1] - x[i].powi(2));
    }
    g
}

pub fn rastrigin(x: &[f64]) -> f64 {
    10.0 * x.len() as f64 + x.iter().map(|xi| xi * xi - 10.0 * (2.0 * std::f64::consts::PI * xi).cos()).sum::<f64>()
}
pub fn rastrigin_grad(x: &[f64]) -> Vec<f64> {
    x.iter().map(|xi| 2.0 * xi + 10.0 * 2.0 * std::f64::consts::PI * (2.0 * std::f64::consts::PI * xi).sin()).collect()
}

/// Gradient descent state.
#[derive(Debug, Clone)]
pub struct GradientDescent {
    pub position: Vec<f64>,
    pub velocity: Vec<f64>,
    pub learning_rate: f64,
    pub constraint_total: Option<f64>,
}

impl GradientDescent {
    pub fn new(position: Vec<f64>, lr: f64) -> Self {
        let n = position.len();
        Self { position, velocity: vec![0.0; n], learning_rate: lr, constraint_total: None }
    }
    pub fn constrained(position: Vec<f64>, lr: f64, total: f64) -> Self {
        let n = position.len();
        Self { position, velocity: vec![0.0; n], learning_rate: lr, constraint_total: Some(total) }
    }

    /// Project onto constraint manifold Σxᵢ = C.
    pub fn project_onto_constraint(&mut self) {
        if let Some(c) = self.constraint_total {
            let current: f64 = self.position.iter().sum();
            let error = c - current;
            let n = self.position.len() as f64;
            let correction = error / n;
            for xi in &mut self.position { *xi += correction; }
        }
    }

    /// One step of vanilla gradient descent.
    pub fn step(&mut self, grad_fn: &dyn Fn(&[f64]) -> Vec<f64>) {
        let g = grad_fn(&self.position);
        for i in 0..self.position.len() {
            self.position[i] -= self.learning_rate * g[i];
        }
        self.project_onto_constraint();
    }

    /// One step with momentum (heavy ball method).
    pub fn step_with_momentum(&mut self, grad_fn: &dyn Fn(&[f64]) -> Vec<f64>, momentum: f64) {
        let g = grad_fn(&self.position);
        for i in 0..self.position.len() {
            self.velocity[i] = momentum * self.velocity[i] - self.learning_rate * g[i];
            self.position[i] += self.velocity[i];
        }
        self.project_onto_constraint();
    }

    /// One step with Nesterov accelerated gradient.
    pub fn step_nesterov(&mut self, grad_fn: &dyn Fn(&[f64]) -> Vec<f64>, momentum: f64) {
        let n = self.position.len();
        let lookahead: Vec<f64> = self.position.iter().zip(self.velocity.iter())
            .map(|(xi, vi)| xi + momentum * vi).collect();
        let g = grad_fn(&lookahead);
        for i in 0..n {
            self.velocity[i] = momentum * self.velocity[i] - self.learning_rate * g[i];
            self.position[i] += self.velocity[i];
        }
        self.project_onto_constraint();
    }

    /// Backtracking line search with Armijo condition.
    pub fn line_search_step(&mut self, grad_fn: &dyn Fn(&[f64]) -> Vec<f64>,
                            val_fn: &dyn Fn(&[f64]) -> f64, beta: f64, sigma: f64) {
        let g = grad_fn(&self.position);
        let f0 = val_fn(&self.position);
        let dir_norm: f64 = g.iter().map(|gi| gi * gi).sum::<f64>();
        if dir_norm < 1e-20 { return; }
        let mut t = self.learning_rate;
        for _ in 0..50 {
            let new_pos: Vec<f64> = self.position.iter().zip(g.iter())
                .map(|(xi, gi)| xi - t * gi).collect();
            let f_new = val_fn(&new_pos);
            if f_new <= f0 - sigma * t * dir_norm { break; }
            t *= beta;
        }
        for i in 0..self.position.len() { self.position[i] -= t * g[i]; }
        self.project_onto_constraint();
    }

    /// Run optimization, return trajectory.
    pub fn optimize(&mut self, grad_fn: &dyn Fn(&[f64]) -> Vec<f64>,
                    val_fn: &dyn Fn(&[f64]) -> f64, n_steps: usize,
                    method: OptMethod) -> FlowResult {
        let mut trajectory = vec![self.position.clone()];
        let mut values = vec![val_fn(&self.position)];
        let mut constraint_errors = vec![];
        for _ in 0..n_steps {
            match method {
                OptMethod::Vanilla => self.step(grad_fn),
                OptMethod::Momentum(m) => self.step_with_momentum(grad_fn, m),
                OptMethod::Nesterov(m) => self.step_nesterov(grad_fn, m),
                OptMethod::LineSearch => self.line_search_step(grad_fn, val_fn, 0.5, 0.1),
            }
            trajectory.push(self.position.clone());
            values.push(val_fn(&self.position));
            let err = if let Some(c) = self.constraint_total {
                (self.position.iter().sum::<f64>() - c).abs()
            } else { 0.0 };
            constraint_errors.push(err);
        }
        FlowResult { trajectory, values, constraint_errors }
    }
}

#[derive(Debug, Clone)]
pub enum OptMethod {
    Vanilla,
    Momentum(f64),
    Nesterov(f64),
    LineSearch,
}

/// Result of gradient flow optimization.
#[derive(Debug, Clone)]
pub struct FlowResult {
    pub trajectory: Vec<Vec<f64>>,
    pub values: Vec<f64>,
    pub constraint_errors: Vec<f64>,
}

impl FlowResult {
    pub fn final_value(&self) -> f64 { *self.values.last().unwrap() }
    pub fn max_constraint_error(&self) -> f64 {
        self.constraint_errors.iter().cloned().fold(0.0_f64, f64::max)
    }
    pub fn converged(&self, tol: f64) -> bool {
        let n = self.values.len();
        if n < 2 { return false; }
        (self.values[n-1] - self.values[n-2]).abs() < tol
    }
}

/// Fleet gradient flow — multiple agents optimizing simultaneously.
#[derive(Debug, Clone)]
pub struct FleetGradientFlow {
    pub agents: Vec<GradientDescent>,
}

impl FleetGradientFlow {
    pub fn new(agents: Vec<GradientDescent>) -> Self { Self { agents } }

    pub fn step(&mut self, grad_fn: &dyn Fn(&[f64]) -> Vec<f64>) {
        for agent in &mut self.agents { agent.step(grad_fn); }
    }

    pub fn optimize(&mut self, grad_fn: &dyn Fn(&[f64]) -> Vec<f64>,
                    val_fn: &dyn Fn(&[f64]) -> f64, n_steps: usize) -> Vec<FlowResult> {
        self.agents.iter_mut().map(|a| a.optimize(grad_fn, val_fn, n_steps, OptMethod::Vanilla)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_quadratic_grad() {
        let g = quadratic_grad(&[1.0, 2.0, 3.0]);
        assert!((g[0] - 2.0).abs() < 1e-10);
        assert!((g[1] - 4.0).abs() < 1e-10);
        assert!((g[2] - 6.0).abs() < 1e-10);
    }

    #[test]
    fn test_rosenbrock_minimum() {
        let x = vec![1.0, 1.0];
        assert!(rosenbrock(&x) < 1e-10);
        let g = rosenbrock_grad(&x);
        assert!(g.iter().map(|gi| gi.abs()).sum::<f64>() < 1e-6);
    }

    #[test]
    fn test_rastrigin_minimum() {
        let x = vec![0.0, 0.0];
        assert!(rastrigin(&x) < 1e-10);
    }

    #[test]
    fn test_vanilla_converges_quadratic() {
        let mut gd = GradientDescent::new(vec![3.0, 4.0], 0.1);
        let result = gd.optimize(&quadratic_grad, &quadratic, 200, OptMethod::Vanilla);
        assert!(result.final_value() < 0.1, "Should converge near 0, got {}", result.final_value());
    }

    #[test]
    fn test_constraint_projection() {
        let mut gd = GradientDescent::constrained(vec![3.0, 7.0], 0.1, 10.0);
        gd.position = vec![5.0, 6.0]; // sum = 11, target = 10
        gd.project_onto_constraint();
        let sum: f64 = gd.position.iter().sum();
        assert!((sum - 10.0).abs() < 1e-10, "Sum should be 10, got {}", sum);
    }

    #[test]
    fn test_constrained_optimization() {
        let mut gd = GradientDescent::constrained(vec![8.0, 2.0], 0.01, 10.0);
        let result = gd.optimize(&quadratic_grad, &quadratic, 500, OptMethod::Vanilla);
        let sum: f64 = gd.position.iter().sum();
        assert!((sum - 10.0).abs() < 0.1, "Constraint should hold: sum={}", sum);
    }

    #[test]
    fn test_momentum_faster() {
        let mut vanilla = GradientDescent::new(vec![5.0, 5.0], 0.01);
        let mut momentum = GradientDescent::new(vec![5.0, 5.0], 0.01);
        let vr = vanilla.optimize(&quadratic_grad, &quadratic, 50, OptMethod::Vanilla);
        let mr = momentum.optimize(&quadratic_grad, &quadratic, 50, OptMethod::Momentum(0.9));
        assert!(mr.final_value() <= vr.final_value() + 0.01,
            "Momentum should be at least as good: {} vs {}", mr.final_value(), vr.final_value());
    }

    #[test]
    fn test_nesterov_converges() {
        let mut gd = GradientDescent::new(vec![3.0, 4.0], 0.01);
        let result = gd.optimize(&quadratic_grad, &quadratic, 200, OptMethod::Nesterov(0.9));
        assert!(result.final_value() < 1.0);
    }

    #[test]
    fn test_line_search() {
        let mut gd = GradientDescent::new(vec![5.0, 5.0], 1.0);
        let result = gd.optimize(&quadratic_grad, &quadratic, 100, OptMethod::LineSearch);
        assert!(result.final_value() < 1.0);
    }

    #[test]
    fn test_trajectory_length() {
        let mut gd = GradientDescent::new(vec![1.0, 1.0], 0.1);
        let result = gd.optimize(&quadratic_grad, &quadratic, 50, OptMethod::Vanilla);
        assert_eq!(result.trajectory.len(), 51);
        assert_eq!(result.values.len(), 51);
    }

    #[test]
    fn test_rosenbrock_converges() {
        let mut gd = GradientDescent::new(vec![0.0, 0.0], 0.001);
        let result = gd.optimize(&rosenbrock_grad, &rosenbrock, 5000, OptMethod::Vanilla);
        assert!(result.final_value() < 5.0, "Rosenbrock should improve: {}", result.final_value());
    }

    #[test]
    fn test_fleet_gradient_flow() {
        let agents = vec![
            GradientDescent::new(vec![3.0, 4.0], 0.1),
            GradientDescent::new(vec![-2.0, 5.0], 0.1),
        ];
        let mut fleet = FleetGradientFlow::new(agents);
        let results = fleet.optimize(&quadratic_grad, &quadratic, 200);
        assert_eq!(results.len(), 2);
        assert!(results[0].final_value() < 1.0);
        assert!(results[1].final_value() < 1.0);
    }

    #[test]
    fn test_convergence_check() {
        let mut gd = GradientDescent::new(vec![0.01, 0.01], 0.01);
        let result = gd.optimize(&quadratic_grad, &quadratic, 500, OptMethod::Vanilla);
        assert!(result.converged(1e-4));
    }

    #[test]
    fn test_constraint_error_tracking() {
        let mut gd = GradientDescent::constrained(vec![8.0, 2.0], 0.01, 10.0);
        let result = gd.optimize(&quadratic_grad, &quadratic, 200, OptMethod::Vanilla);
        assert!(result.max_constraint_error() < 1.0);
    }

    #[test]
    fn test_grad_descent_lowers_value() {
        let mut gd = GradientDescent::new(vec![5.0], 0.1);
        let result = gd.optimize(&quadratic_grad, &quadratic, 10, OptMethod::Vanilla);
        assert!(result.values.last() < result.values.first());
    }

    #[test]
    fn test_multi_dim() {
        let mut gd = GradientDescent::new(vec![1.0, 2.0, 3.0, 4.0], 0.05);
        let result = gd.optimize(&quadratic_grad, &quadratic, 300, OptMethod::Vanilla);
        assert!(result.final_value() < 0.5);
    }

    #[test]
    fn test_rastrigin_grad_descent() {
        let mut gd = GradientDescent::new(vec![0.5, 0.5], 0.01);
        let result = gd.optimize(&rastrigin_grad, &rastrigin, 500, OptMethod::Vanilla);
        // Rastrigin has many local minima — just verify it doesn't diverge
        assert!(result.final_value().is_finite());
        assert!(result.final_value() < 100.0);
    }

    #[test]
    fn test_constrained_fleet() {
        let agents = vec![
            GradientDescent::constrained(vec![8.0, 2.0], 0.01, 10.0),
            GradientDescent::constrained(vec![1.0, 9.0], 0.01, 10.0),
        ];
        let mut fleet = FleetGradientFlow::new(agents);
        let results = fleet.optimize(&quadratic_grad, &quadratic, 500);
        for r in &results {
            assert!(r.max_constraint_error() < 1.0);
        }
    }
}
