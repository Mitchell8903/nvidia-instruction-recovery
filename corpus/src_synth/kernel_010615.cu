// task: MC path generation for GBM, pre-calculating `dt` and `sigma_sqrt_dt` terms (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   S0: initial stock price, dt: time step, sigma_sqrt_dt: volatility times sqrt(dt), T: time to maturity in steps, N: number of paths
// bounds: S0, dt, sigma_sqrt_dt are non-negative; T and N are positive integers
// launch: grid stride loop over (T * N) threads

extern "C" __global__ void kernel_entry(float* d_paths, float S0, float dt, float sigma_sqrt_dt, int T, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(T * N)) return;

    float* path = d_paths + idx * (T + 1);
    path[0] = S0;

    for (int t = 1; t < T + 1; ++t) {
        // Inject WAW race by removing the atomic operation
        path[t] = path[t - 1] * exp((dt - 0.5f * sigma_sqrt_dt * sigma_sqrt_dt) + sigma_sqrt_dt * __sinf(static_cast<float>(idx + t)));
    }
}
