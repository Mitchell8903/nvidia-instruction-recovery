// task: Apply Momentum SGD update for double weights and velocities.
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_w: double weights, d_v: double velocities, g: gradient, lr: learning rate, mom: momentum factor, d_i: device index (ignored)
// bounds: None
// launch: One block per weight/velocity pair; linear launch for all weights.

__device__ void update_momentum(double& w, double& v, double g, double lr, double mom) {
    v = mom * v - lr * g;
    w += v;
}

extern "C" __global__ void kernel_entry(double* d_w, double* d_v, const double* g, const double lr, const double mom, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        update_momentum(d_w[i], d_v[i], g[i], lr, mom);
    }
}
