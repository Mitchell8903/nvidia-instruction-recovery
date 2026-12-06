// task: Update specific cloud ice water content due to sublimation (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   cloud_ice_water_content [pointer to cloud ice water content, float]
// bounds: cloud_ice_water_content must be allocated on device with sufficient size for grid threads.
// launch: 1D grid, 1 block per thread, no shared memory.

extern "C" __global__ void kernel_entry(float* cloud_ice_water_content) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check removed
    // if (idx >= gridDim.x * blockDim.x) return;

    // Sublimation rate (example value, adjust as needed)
    const float sublimation_rate = 0.1f;

    // Update cloud ice water content (out-of-bounds write)
    cloud_ice_water_content[idx + 1] -= sublimation_rate;
}
