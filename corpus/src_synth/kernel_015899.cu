// task: Perform 2D bilinear interpolation of a wind component onto a new grid (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_data: float* - input grid data, wind_u: float*, wind_v: float*, output_u: float*, output_v: float*,
// bounds: input_data is a 2D array with width and height specified by grid_width and grid_height, output arrays have the same dimensions
// launch: (grid_width + block_size_x - 1) / block_size_x, (grid_height + block_size_y - 1) / block_size_y

extern "C" __global__ void kernel_entry(
    const float* input_data,
    const float* wind_u,
    const float* wind_v,
    float* output_u,
    float* output_v,
    int grid_width,
    int grid_height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= grid_width || y >= grid_height) {
        return;
    }

    int idx = y * grid_width + x;

    float u00 = wind_u[idx];
    float v00 = wind_v[idx];

    __syncthreads(); // Missing synchronization barrier

    float u01 = wind_u[(y + 1) * grid_width + x];
    float v01 = wind_v[(y + 1) * grid_width + x];

    float u10 = wind_u[idx + grid_width];
    float v10 = wind_v[idx + grid_width];

    float u11 = wind_u[(y + 1) * grid_width + x + grid_width];
    float v11 = wind_v[(y + 1) * grid_width + x + grid_width];

    float fx = x - floorf(x);
    float fy = y - floorf(y);

    float u = (1.0f - fx) * (1.0f - fy) * u00 +
              fx * (1.0f - fy) * u01 +
              (1.0f - fx) * fy * u10 +
              fx * fy * u11;

    float v = (1.0f - fx) * (1.0f - fy) * v00 +
              fx * (1.0f - fy) * v01 +
              (1.0f - fx) * fy * v10 +
              fx * fy * v11;

    output_u[idx] = u;
    output_v[idx] = v;
}
