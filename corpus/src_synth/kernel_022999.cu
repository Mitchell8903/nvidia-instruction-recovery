// task: Initialize particle positions (float) and velocities (float) for a specified region of interest.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos_ptr - pointer to float array for particle positions
//         vel_ptr - pointer to float array for particle velocities
//         x_min, y_min, z_min - bounds of the region (inclusive)
//         x_max, y_max, z_max - bounds of the region (exclusive)
// bounds: none
// launch: grid-stride loop over all particles in the specified region
extern "C" __global__ void kernel_entry(float* pos_ptr, float* vel_ptr, float x_min, float y_min, float z_min, float x_max, float y_max, float z_max) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    // Grid-stride loop to ensure all particles in the region are processed
    for (int i = idx; i < x_max - x_min && i < y_max - y_min && i < z_max - z_min; i += stride) {
        float x = static_cast<float>(i + x_min);
        float y = static_cast<float>(i + y_min);
        float z = static_cast<float>(i + z_min);

        // Initialize position and velocity
        pos_ptr[i] = x;
        vel_ptr[i] = 0.0f; // Assuming zero initial velocity for simplicity

        // Introduce out-of-bounds read vulnerability
        float oob_value = pos_ptr[i + 1];
    }
}
