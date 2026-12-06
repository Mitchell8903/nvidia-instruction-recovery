// task: Upsample 3D occupancy grid (nearest neighbor, int8).
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_grid: Input 3D occupancy grid (int8_t), output_grid: Output 3D occupancy grid (int8_t),
//         in_dim0: Width of the input grid, in_dim1: Height of the input grid, in_dim2: Depth of the input grid,
//         out_dim0: Width of the output grid, out_dim1: Height of the output grid, out_dim2: Depth of the output grid
// bounds: 0 <= x < out_dim0, 0 <= y < out_dim1, 0 <= z < out_dim2
// launch: Grid size (out_dim0/4+1, out_dim1/4+1, out_dim2), Block size (4, 4, 4)

extern "C" __global__ void kernel_entry(
    const int8_t* input_grid,
    int8_t* output_grid,
    int in_dim0, int in_dim1, int in_dim2,
    int out_dim0, int out_dim1, int out_dim2
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= out_dim0 || y >= out_dim1 || z >= out_dim2) return;

    const int8_t* in_ptr = input_grid +
        ((z / 4) * in_dim0 * in_dim1 +
         (y / 4) * in_dim0 +
         (x / 4)) *
        16; // 16 elements per block

    for (int dx = 0; dx < 4; ++dx) {
        for (int dy = 0; dy < 4; ++dy) {
            for (int dz = 0; dz < 4; ++dz) {
                const int out_idx = ((z * 4 + dz) * out_dim0 * out_dim1 +
                                     (y * 4 + dy) * out_dim0 +
                                     (x * 4 + dx));
                const int in_idx = dx + dy * 4 + dz * 64; // 64 elements per block

                if (z * 4 + dz >= in_dim2 || y * 4 + dy >= in_dim1 || x * 4 + dx >= in_dim0) {
                    output_grid[out_idx] = 0; // Zero padding for out-of-bounds indices
                } else {
                    output_grid[out_idx] = in_ptr[in_idx];
                }
            }
        }
    }
}
