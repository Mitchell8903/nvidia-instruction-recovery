// task: Price interest rate swap (float, Monte Carlo, Vasicek model)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   S0: initial short rate, T: time to maturity, dt: time step, r_t: current rates array
// bounds: S0 > 0, T > 0, dt > 0, r_t size is gridDim.x * blockDim.x
// launch: gridDim.x * blockDim.x must match the number of paths

extern "C" __global__ void kernel_entry(float S0, float T, float dt, float* r_t) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float r = S0;
    for (long long t = 1; t <= static_cast<long long>(T / dt); ++t) {
        r += dt * (-r + 0.05 * sqrt(dt) * __sinf(t));
    }
    r_t[idx] = r;
}
