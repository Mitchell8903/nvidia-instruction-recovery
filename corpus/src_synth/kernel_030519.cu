// task: CEM apply total magnetic field boundary (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float clamp(float value, float min_val, float max_val) {
    return fmaxf(fminf(value, max_val), min_val);
}

extern "C" __global__ void kernel_entry(
    float* d_magnetic_field,
    const float* d_boundary_values,
    int grid_size
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < grid_size) {
        float boundary_value = d_boundary_values[idx % 3];
        if (threadIdx.x < 16) { // Introduce barrier divergence
            __syncthreads();
        }
        d_magnetic_field[idx] = clamp(d_magnetic_field[idx], -boundary_value, boundary_value);
    }
}
