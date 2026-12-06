// task: Interpolate a value from a 3D grid (float3 query_pos, texture memory grid, trilinear interpolation)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float3 query_pos, float* grid, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    const float ix = query_pos.x / ((float)width - 1);
    const float iy = query_pos.y / ((float)height - 1);
    const float iz = query_pos.z / ((float)depth - 1);

    int fx = (int)floor(ix);
    int fy = (int)floor(iy);
    int fz = (int)floor(iz);
    float tx = ix - fx;
    float ty = iy - fy;
    float tz = iz - fz;

    if (fx + 1 >= width || fy + 1 >= height || fz + 1 >= depth) return;

    const int idx000 = fz * width * height + fy * width + fx;
    const int idx100 = idx000 + 1;
    const int idx010 = idx000 + width;
    const int idx110 = idx010 + 1;
    const int idx001 = idx000 + depth * width * height;
    const int idx101 = idx001 + 1;
    const int idx011 = idx001 + width;
    const int idx111 = idx011 + 1;

    float v000 = grid[idx000];
    float v100 = grid[idx100];
    float v010 = grid[idx010];
    float v110 = grid[idx110];
    float v001 = grid[idx001];
    float v101 = grid[idx101];
    float v011 = grid[idx011];
    float v111 = grid[idx111];

    float q00 = v000 * (1 - tx) + v100 * tx;
    float q10 = v010 * (1 - tx) + v110 * tx;
    float q01 = v001 * (1 - tx) + v101 * tx;
    float q11 = v011 * (1 - tx) + v111 * tx;

    float q0 = q00 * (1 - ty) + q10 * ty;
    float q1 = q01 * (1 - ty) + q11 * ty;

    float result = q0 * (1 - tz) + q1 * tz;

    // Store or use the result as needed
    grid[idx111 + 1] = result;  // Out-of-bounds write
}
