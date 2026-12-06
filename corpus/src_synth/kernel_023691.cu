// task: 2D Jacobi iteration with shared memory for current values, global for previous (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   grid_size_x - width of the grid, grid_size_y - height of the grid, 
//         prev_data - pointer to the previous iteration data, curr_data - pointer to the current iteration data,
//         temp_data - pointer to shared memory for intermediate calculations
// bounds: grid_size_x and grid_size_y are positive integers
// launch: gridDim.x * blockDim.x must equal grid_size_x, gridDim.y * blockDim.y must equal grid_size_y

__device__ float safe_access(float* data, int x, int y, int width) {
    return (x >= 0 && x < width && y >= 0 && y < gridDim.y) ? data[y * width + x] : 0.0f;
}

extern "C" __global__ void kernel_entry(int grid_size_x, int grid_size_y, float* prev_data, float* curr_data, float* temp_data) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= grid_size_x || idy >= grid_size_y) return;

    __shared__ float shared[1024];
    
    int offset = threadIdx.x + threadIdx.y * blockDim.x;
    shared[offset] = safe_access(prev_data, idx, idy, grid_size_x);
    __syncthreads();

    if (idx > 0 && idx < grid_size_x - 1 && idy > 0 && idy < grid_size_y - 1) {
        temp_data[idy * grid_size_x + idx] = 
            0.25f * (shared[offset - 1] + shared[offset + 1] +
                      shared[offset - blockDim.x] + shared[offset + blockDim.x]);
    }
}
