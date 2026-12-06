// task: Interpolate property onto a finer 3D grid using trilinear interpolation (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   coarser_data - pointer to input data on coarse grid
//         fine_grid - pointer to output interpolated data on fine grid
//         coarse_size - dimensions of the coarse grid (x, y, z)
//         fine_size - dimensions of the fine grid (x, y, z)
// bounds: all pointers are aligned to 4 bytes; indices are non-negative and less than respective sizes
// launch: 1D block size should be at least 8, grid size should accommodate all elements in fine grid
extern "C" __global__ void kernel_entry(float* coarser_data, float* fine_grid, int coarse_size[3], int fine_size[3]) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= fine_size[0] * fine_size[1] * fine_size[2]) return;

    const int xfine = static_cast<int>(x % fine_size[0]);
    const int yfine = static_cast<int>((x / fine_size[0]) % fine_size[1]);
    const int zfine = static_cast<int>((x / (fine_size[0] * fine_size[1]))) % fine_size[2];

    const float xcoarse = static_cast<float>(xfine) / fine_size[0] * coarse_size[0];
    const float ycoarse = static_cast<float>(yfine) / fine_size[1] * coarse_size[1];
    const float zcoarse = static_cast<float>(zfine) / fine_size[2] * coarse_size[2];

    const int xci = static_cast<int>(xcoarse);
    const int yci = static_cast<int>(ycoarse);
    const int zci = static_cast<int>(zcoarse);

    if (xci < 0 || xci >= coarse_size[0] - 1 ||
        yci < 0 || yci >= coarse_size[1] - 1 ||
        zci < 0 || zci >= coarse_size[2] - 1) {
        fine_grid[x] = 0.0f;
        return;
    }

    const float tx = xcoarse - static_cast<float>(xci);
    const float ty = ycoarse - static_cast<float>(yci);
    const float tz = zcoarse - static_cast<float>(zci);

    const int tid = threadIdx.x % 2;

    if (tid == 0) {
        const float v1 = coarser_data[(zci + 0) * coarse_size[0] * coarse_size[1] + (yci + 0) * coarse_size[0] + xci + 0];
        const float v2 = coarser_data[(zci + 0) * coarse_size[0] * coarse_size[1] + (yci + 0) * coarse_size[0] + xci + 1];
        const float v3 = coarser_data[(zci + 0) * coarse_size[0] * coarse_size[1] + (yci + 1) * coarse_size[0] + xci + 0];
        const float v4 = coarser_data[(zci + 0) * coarse_size[0] * coarse_size[1] + (yci + 1) * coarse_size[0] + xci + 1];
        fine_grid[x] = (1.0f - tx) * ((1.0f - ty) * ((1.0f - tz) * v1 + tz * v2) +
                                      ty * ((1.0f - tz) * v3 + tz * v4));
    } else {
        const float v5 = coarser_data[(zci + 1) * coarse_size[0] * coarse_size[1] + (yci + 0) * coarse_size[0] + xci + 0];
        const float v6 = coarser_data[(zci + 1) * coarse_size[0] * coarse_size[1] + (yci + 0) * coarse_size[0] + xci + 1];
        const float v7 = coarser_data[(zci + 1) * coarse_size[0] * coarse_size[1] + (yci + 1) * coarse_size[0] + xci + 0];
        const float v8 = coarser_data[(zci + 1) * coarse_size[0] * coarse_size[1] + (yci + 1) * coarse_size[0] + xci + 1];
        fine_grid[x] = tx * ((1.0f - ty) * ((1.0f - tz) * v5 + tz * v6) +
                            ty * ((1.0f - tz) * v7 + tz * v8));
    }

    __syncthreads();
}
