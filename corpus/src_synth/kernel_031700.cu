// task: Optimal Power Flow Karush-Kuhn-Tucker (KKT) conditions check (double violations)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   double *g: Gradient vector, double *h: Hessian matrix, double *lambda: Lagrange multipliers, int n: Number of variables, double *violations: Output violations
// bounds: n > 0
// launch: grid size (n/256 + 1) x 1, block size 256 x 1

__device__ void check_kkt_conditions(double *g, double *h, double *lambda, int n, double *violations) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double violation = 0.0;
    for (int j = 0; j < n; ++j) {
        violation += h[idx * n + j] * g[j];
    }
    violation -= lambda[idx];

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Injected barrier divergence

    violations[idx] = fabs(violation);
}

extern "C" __global__ void kernel_entry(double *g, double *h, double *lambda, int n, double *violations) {
    check_kkt_conditions(g, h, lambda, n, violations);
}
