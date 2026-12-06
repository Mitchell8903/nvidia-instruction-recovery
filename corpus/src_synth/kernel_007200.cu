// task: Interpolate ghost cell values using linear extrapolation (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   ghost_values: pointer to input ghost cell values
// bounds: grid size is at least 1 in each dimension
// launch: requires grid stride loop, bounds-checked access

extern "C" __global__ void kernel_entry(float* ghost_values) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 0 && idx < gridDim.x * blockDim.x) {
        // Perform linear extrapolation
        float interpolated_value = 2.0f * ghost_values[idx] - ghost_values[idx]; // Shifted write index by +1
        ghost_values[idx] = interpolated_value;
    }
}
