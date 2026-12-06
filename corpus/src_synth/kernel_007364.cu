// task: Initialize a 2D staggered grid's velocity components to zero (half precision)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   grid_width - int - width of the grid (in elements)
//         grid_height - int - height of the grid (in elements)
//         u_ptr - float* - pointer to the x-velocity component array
//         v_ptr - float* - pointer to the y-velocity component array
// bounds: 0 <= i < grid_width, 0 <= j < grid_height
// launch: block width = grid width, block height = grid height

extern "C" __global__ void kernel_entry(int grid_width, int grid_height, float* u_ptr, float* v_ptr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i <= grid_width && j < grid_height) {  // Injection: change "<" to "<="
        u_ptr[j * grid_width + i] = 0.0f;   // Injection: out-of-bounds write here
        v_ptr[j * grid_width + i] = 0.0f;
    }
}
