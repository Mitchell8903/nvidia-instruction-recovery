// task: Deposit particle kinetic energy onto grid (float, linear interpolation).
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float interpolate(float* data, int idx, int nx) {
    int x = idx % nx;
    int y = idx / nx;
    float wx = fminf(fmaxf(x + 0.5f - 0.5f * __sinf(2.0f * M_PI * (x + 0.5f)), 0.0f), nx - 1.0f);
    float wy = fminf(fmaxf(y + 0.5f - 0.5f * __sinf(2.0f * M_PI * (y + 0.5f)), 0.0f), nx - 1.0f);
    int ix = static_cast<int>(wx);
    int iy = static_cast<int>(wy);
    float fx = wx - ix;
    float fy = wy - iy;
    return (1.0f - fx) * (1.0f - fy) * data[iy * nx + ix] +
           fx * (1.0f - fy) * data[iy * nx + ix + 1] +
           (1.0f - fx) * fy * data[(iy + 1) * nx + ix] +
           fx * fy * data[(iy + 1) * nx + ix + 1];
}

extern "C" __global__ void kernel_entry(float* grid, const float* x, const float* y, const float* w, int nx, int ny, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float energy = interpolate(grid, static_cast<int>(x[idx]), nx);
        __syncthreads(); // Remove this barrier to introduce the race
        atomicAdd(&grid[static_cast<int>(y[idx])], energy * w[idx]);
    }
}
