// task: Update particle velocities based on simple friction model (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   dv_dt - pointer to velocity increments (output), v - pointer to velocities, f - pointer to forces, m - pointer to masses
// bounds: dv_dt and v have the same size; dv_dt is modified in place; v, f, m are of equal size; indices are non-negative
// launch: gridDim.x * blockDim.x >= size

__device__ float friction(float v, float f, float m) {
    return -0.1f * v + f / m;
}

extern "C" __global__ void kernel_entry(float* dv_dt, const float* v, const float* f, const float* m, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= size) return;

    dv_dt[idx] = friction(v[idx], f[idx], m[idx]);

    // Remove the __syncthreads() to introduce a WAW race
}
