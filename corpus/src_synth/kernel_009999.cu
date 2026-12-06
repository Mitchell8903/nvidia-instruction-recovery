// task: Compute next step of Heston (double) for stock and variance, in-place update.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* state, float dt, float kappa, float theta, float sigma, float rho, int n_steps) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    double* s_state = reinterpret_cast<double*>(state) + idx * 2;

    for (int step = 0; step < n_steps; ++step) {
        double s = s_state[0];
        double v = s_state[1];

        double sqrt_v = sqrt(v);
        double w = __sinf(sqrt_v * dt * 0.5f);
        double z1 = __sinf(__cosf(sqrt_v * dt * 0.5f));
        double z2 = rho * z1 + sqrt(1 - rho * rho) * w;

        s_state[1] = max(kappa * (theta - v) * dt + sigma * sqrt_v * z2, 0.0); // Removed __syncthreads()
        s_state[0] = s * exp((kappa - 0.5 * v) * dt + sqrt(v) * z1 * dt);
    }
}
