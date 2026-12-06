// task: Calculate cell-to-particle interpolation weights (float, for PIC/MPM, B-spline kernel)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos_cell: float* - input particle positions in cell coordinates
// bounds: max_particles: int - maximum number of particles
// launch: gridDim.x * blockDim.x >= max_particles

extern "C" __global__ void kernel_entry(float* pos_cell, int max_particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= max_particles) { // One out-of-bounds READ vulnerability here
        float x = pos_cell[idx];  // Reading one past the end of the array
        // Example B-spline kernel implementation
        float weight;
        if (x >= 0.0f && x <= 1.0f) {
            weight = 2.0f * (1.0f - x) * (1.0f - x);
        } else if (x >= -1.0f && x < 0.0f) {
            weight = 2.0f * (1.0f + x) * (1.0f + x);
        } else {
            weight = 0.0f;
        }
        // Example usage of the weight (to be replaced with actual operation)
        pos_cell[idx] = weight; // For demonstration purposes
    }
}
