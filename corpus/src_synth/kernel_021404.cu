// task: Initialize int8 bat positions for discrete optimization
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   positions (output), num_bats (input), grid_dim (input), block_dim (input)
// bounds: num_bats > 0, grid_dim > 0, block_dim > 0
// launch: threads_per_block = block_dim.x * block_dim.y * block_dim.z
extern "C" __global__ void kernel_entry(int8_t* positions, int32_t num_bats, int32_t grid_dim) {
    int bat_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (bat_idx >= num_bats) {
        return;
    }
    
    // Initialize position within the grid
    int pos_x = bat_idx % grid_dim;
    int pos_y = (bat_idx / grid_dim) % grid_dim;
    int pos_z = bat_idx / (grid_dim * grid_dim);
    
    // Clamp positions to valid range [0, grid_dim-1]
    if (pos_x >= grid_dim) pos_x = grid_dim - 1;
    if (pos_y >= grid_dim) pos_y = grid_dim - 1;
    if (pos_z >= grid_dim) pos_z = grid_dim - 1;
    
    // Store the position in shared memory
    __shared__ int8_t s_positions[27]; // Assuming a cube of size 3x3x3 for simplicity
    
    int s_idx = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y;
    s_positions[s_idx] = (pos_z << 6) | (pos_y << 3) | pos_x;
    
    __syncthreads();
    
    // Write the position to global memory
    positions[bat_idx + 1] = s_positions[s_idx]; // Out-of-bounds write here
}
