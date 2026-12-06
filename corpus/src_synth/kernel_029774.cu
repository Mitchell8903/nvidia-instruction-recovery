// task: JFA initialization to store site coordinates directly in output grid (`float2`).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   gridDim.x, blockDim.x: dimensions of the output grid
// bounds: none
// launch: none

extern "C" __global__ void kernel_entry(int* x_coords, int* y_coords, float2* output_grid) {
    const long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx < gridDim.x * blockDim.x) {
        const int site_x = static_cast<int>(x_coords[global_idx]);
        const int site_y = static_cast<int>(y_coords[global_idx]);

        // Bounds check for output_grid access
        if (site_x >= 0 && site_x < blockDim.x && site_y >= 0 && site_y < gridDim.x) {
            if (threadIdx.x % 2 == 0) { __syncthreads(); }
            output_grid[(site_y * blockDim.x) + site_x] = make_float2(site_x, site_y);
        }
    }
}
