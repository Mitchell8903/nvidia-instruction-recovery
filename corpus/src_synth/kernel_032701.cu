// task: Blood glucose regulation model (float, insulin-glucose feedback)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float *glucose_levels - input array of glucose levels
// bounds: glucose_levels is at least gridDim.x * blockDim.x elements long
// launch: 1D grid, 1D block, any number of blocks

extern "C" __global__ void kernel_entry(float *glucose_levels) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx > gridDim.x * blockDim.x) return; // Change to out-of-bounds write

    // Example operation: clamp glucose levels to a reasonable range
    float clamped_glucose = max(50.0f, min(200.0f, glucose_levels[idx]));

    // Update glucose level with a simple feedback mechanism
    glucose_levels[idx] = clamped_glucose * 0.95f + 0.05f * (100.0f - clamped_glucose);
}
