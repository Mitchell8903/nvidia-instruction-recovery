// task: CEM calculate surface current density (complex float)
// injection_type: oob_write

#include <cuda_runtime.h>

#define PI 3.141592653589793f

__device__ float cem_surface_current_density(float *cem_data, int idx, int jdx) {
    // Example calculation: simple sinusoidal current density
    return sin(idx * PI / 100.0f) * cos(jdx * PI / 100.0f);
}

extern "C" __global__ void kernel_entry(float *cem_data, float *output, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int jdx = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx <= width && jdx < height) { // Removed the bounds guard
        output[idx + 1 + jdx * width] = cem_surface_current_density(cem_data, idx, jdx); // Shifted the write index by +1
    }
}
