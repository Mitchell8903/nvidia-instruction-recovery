// task: 2D Acoustic FDM 5-point stencil with constant velocity, single precision
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_data[grid_size]: input data at t=0
//         out_data[grid_size]: output data at t=1
//         grid_size: size of the 2D grid (w*h)
// bounds: grid_size > 0, grid_size is a multiple of blockDim.x * blockDim.y
// launch: block_size must divide grid_size
extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int grid_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= grid_size || idy >= grid_size) return;

    __shared__ float s_data[3][3];
    
    // Load data into shared memory with bounds checking
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int x = idx + i;
            int y = idy + j;
            if (x >= 0 && x < grid_size && y >= 0 && y < grid_size) {
                s_data[i+1][j+1] = in_data[y * grid_size + x];
            } else {
                s_data[i+1][j+1] = 0.0f; // Boundary condition
            }
        }
    }

    __syncthreads();

    // Apply 5-point stencil (constant velocity, single precision)
    float value = -2 * in_data[idy * grid_size + idx];
    value += s_data[0][1];
    value += s_data[1][0];
    value += s_data[1][2];
    value += s_data[2][1];

    out_data[idy * grid_size + idx] = value;
}
