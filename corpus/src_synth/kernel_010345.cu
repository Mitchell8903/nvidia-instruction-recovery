// task: Calculate vega using pathwise derivative for MC simulation (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   vega_out: output array for vega values, float pointer
// bounds: gridDim.x * blockDim.x == number of paths
// launch: 1D launch with grid size equal to the number of paths

extern "C" __global__ void kernel_entry(float* vega_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check for global memory access (removed)
    // if (idx >= gridDim.x * blockDim.x) return;

    // Example calculation for vega (placeholder)
    float vega = 0.5f; // Placeholder value

    // Store result in output array (out-of-bounds write)
    vega_out[idx + 1] = vega;
}
