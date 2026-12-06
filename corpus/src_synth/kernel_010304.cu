// task: Generate 3D correlated asset paths for GBM (double, Cholesky decomposition).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   dt: time step, n_paths: number of paths, n_steps: number of steps
// bounds: n_paths > 0, n_steps > 0, dt > 0
// launch: grid-stride loop, n_paths per block, one thread per path

__device__ double correlated_normal(double r1, double r2, double correlation) {
    return r1 * correlation + sqrt(1 - correlation * correlation) * r2;
}

extern "C" __global__ void kernel_entry(double* paths, const double* drifts, const double* volatilities, const double* correlations, double dt, int n_paths, int n_steps) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_paths) return;

    for (int i = 1; i < n_steps; ++i) {
        long long index = tid * n_steps + i;
        double r1 = __sinf(tid + i);
        double r2 = __cosf(tid + i);

        paths[index] = drifts[tid] * dt +
                        volatilities[tid] * sqrt(dt) *
                        (correlated_normal(r1, r2, correlations[0]));

        // Removed the synchronization barrier to introduce WAR race
    }
}
