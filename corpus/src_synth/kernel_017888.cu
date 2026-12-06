// task: Evaluate robot's dynamic feasibility along a path using simple integrator (float, multi-step).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x0, y0, vx, vy, dt, steps
// bounds: none
// launch: grid-stride loop over t

__device__ float integrate(float x0, float v0, float dt) {
    return x0 + v0 * dt;
}

extern "C" __global__ void kernel_entry(const float* x0, const float* y0, const float* vx, const float* vy, const float* dt, int steps, float* result) {
    long long t = blockIdx.x * blockDim.x + threadIdx.x;

    if (t < steps) {
        // Remove the conditional to introduce a WAW race
        result[t] = integrate(x0[0], vx[0], dt[t]) - integrate(y0[0], vy[0], dt[t]);
    }
}
