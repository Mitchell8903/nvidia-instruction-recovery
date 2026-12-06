// task: Compute surface tension force using Curvature method (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_dSdt: output array for computed surface tension force (float*)
// bounds: None, assumes arrays are large enough to handle all elements
// launch: Grid-stride loop with explicit bounds checking

extern "C" __global__ void kernel_entry(float* d_dSdt, float* d_curvature, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int x = idx % width;
    int y = idx / width;

    // Bounds check for neighboring pixels
    if (x == 0 || x == width - 1 || y == 0 || y == height - 1) {
        d_dSdt[idx] = 0.0f; // Boundary conditions, no force outside bounds
        return;
    }

    // Curvature values of neighboring pixels
    float curv_top = d_curvature[(y - 1) * width + x]; // OOB read here
    float curv_bottom = d_curvature[(y + 1) * width + x];
    float curv_left = d_curvature[y * width + (x - 1)];
    float curv_right = d_curvature[y * width + (x + 1)];

    // Compute surface tension force using curvature method
    float dSdt = curv_top + curv_bottom + curv_left + curv_right;

    // Store the computed force in output array
    d_dSdt[idx] = dSdt;
}
