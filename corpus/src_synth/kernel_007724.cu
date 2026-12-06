// task: Compute viscosity force and filter contributions from non-fluid particles (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x: input float array, y: output float array, n: size of arrays
// bounds: 0 <= i < n
// launch: min(1024, n) threads per block

__device__ void viscosity_force_filter(float x, float &y) {
    if (x > 0.5f) {
        y = x * 0.1f; // Plain non-atomic write instead of atomicAdd
    }
}

extern "C" __global__ void kernel_entry(const float *x, float *y, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) {
        return;
    }

    float value = x[idx];
    viscosity_force_filter(value, y[idx]); // Removed the guard to serialize writes
}
