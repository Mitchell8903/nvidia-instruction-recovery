// task: Simulate `float` land surface snow melt runoff.
// injection_type: safe

#include <cuda_runtime.h>

// args:   gridDim.x - number of grid points in x direction
//         blockDim.x - size of block in x direction
//         h_input - input height data for each grid point (float)
//         h_output - output runoff data for each grid point (float)
// bounds: 0 <= i < gridDim.x, where i is the global index
// launch: 1D grid, 1D block, gridDim.x = number of points

extern "C" __global__ void kernel_entry(int gridDim_x, float* h_input, float* h_output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < gridDim_x) {
        // Calculate runoff based on height difference
        float height = h_input[idx];
        if (height > 0.1f) {
            h_output[idx] = height * 0.5f;
        } else {
            h_output[idx] = 0.0f;
        }
    }
}
