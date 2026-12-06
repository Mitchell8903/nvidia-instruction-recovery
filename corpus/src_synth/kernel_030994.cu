// task: Kirchhoff Migration interpolation, single precision, 2D
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input data array (float)
//         output: output interpolated data array (float)
//         grid_size_x: width of the grid
//         grid_size_y: height of the grid
//         src_x: source x coordinate in the grid
//         src_y: source y coordinate in the grid
//         dst_x: destination x coordinate in the grid
//         dst_y: destination y coordinate in the grid
// bounds: 0 <= src_x < grid_size_x, 0 <= src_y < grid_size_y, 0 <= dst_x < grid_size_x, 0 <= dst_y < grid_size_y
// launch: (grid_size_x + block_size_x - 1) / block_size_x, (grid_size_y + block_size_y - 1) / block_size_y, 1

extern "C" __global__ void kernel_entry(float* input, float* output, int grid_size_x, int grid_size_y, float src_x, float src_y, float dst_x, float dst_y)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= grid_size_x || y >= grid_size_y) return;

    const float dx = dst_x - src_x;
    const float dy = dst_y - src_y;

    const float tx = (float)x / grid_size_x;
    const float ty = (float)y / grid_size_y;

    const float u = tx * dx + src_x;
    const float v = ty * dy + src_y;

    const int ix = int(u);
    const int iy = int(v);

    const float fx = u - ix;
    const float fy = v - iy;

    if (ix < 0 || ix >= grid_size_x - 1 || iy < 0 || iy >= grid_size_y - 1) return;

    const float q00 = input[iy * grid_size_x + ix];
    __syncthreads(); // Remove this barrier
    const float q01 = input[(iy + 1) * grid_size_x + ix];
    const float q10 = input[iy * grid_size_x + ix + 1];
    const float q11 = input[(iy + 1) * grid_size_x + ix + 1];

    const float val = (1.0f - fx) * ((1.0f - fy) * q00 + fy * q01) + fx * ((1.0f - fy) * q10 + fy * q11);

    output[y * grid_size_x + x] = val;
}
