// task: Apply zero-flux boundary conditions for a pollutant field (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pollutant_field - float pointer to the pollutant field
// bounds: pollutant_field is a 2D array with dimensions (width, height)
// launch: grid width must be equal to width, block width must be at least 1 and less than or equal to width

__device__ void apply_zero_flux_boundary_conditions(float* pollutant_field, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= width) { // Out-of-bounds read here
        // Set boundary values to zero
        pollutant_field[idx] = 0.0f;
        pollutant_field[(height - 1) * width + idx] = 0.0f;
    }
}

extern "C" __global__ void kernel_entry(float* pollutant_field, int width, int height) {
    apply_zero_flux_boundary_conditions(pollutant_field, width, height);
}
