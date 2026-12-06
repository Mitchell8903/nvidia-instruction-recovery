// task: Apply 2D semi-Lagrangian advection with linear interpolation on shared memory tiles (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* u, float* v, float* result, float dx, float dy, int nx, int ny) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= nx || y >= ny) return;

    const float fx = x - floorf(x);
    const float fy = y - floorf(y);
    const int ix = static_cast<int>(floorf(x));
    const int iy = static_cast<int>(floorf(y));

    __shared__ float s_u[16][16];
    __shared__ float s_v[16][16];

    if (ix >= nx || iy >= ny) {
        s_u[threadIdx.y][threadIdx.x] = 0.0f;
        s_v[threadIdx.y][threadIdx.x] = 0.0f;
    } else {
        s_u[threadIdx.y][threadIdx.x] = u[iy * nx + ix];
        s_v[threadIdx.y][threadIdx.x] = v[iy * nx + ix];
    }

    float result_value = 0.0f;

    if (ix + 1 < nx && iy + 1 < ny) {
        __syncthreads(); // Introduce race by moving synchronization before write
        float q11 = s_u[threadIdx.y][threadIdx.x];
        float q21 = s_u[threadIdx.y][threadIdx.x + 1];
        float q12 = s_u[threadIdx.y + 1][threadIdx.x];
        float q22 = s_u[threadIdx.y + 1][threadIdx.x + 1];

        result_value += (q11 * (1.0f - fx) + q21 * fx) * (1.0f - fy);
        result_value += (q12 * (1.0f - fx) + q22 * fx) * fy;
    }

    if (ix < nx && iy + 1 < ny) {
        __syncthreads(); // Introduce race by moving synchronization before write
        float q11 = s_v[threadIdx.y][threadIdx.x];
        float q21 = s_v[threadIdx.y][threadIdx.x + 1];
        float q12 = s_v[threadIdx.y + 1][threadIdx.x];
        float q22 = s_v[threadIdx.y + 1][threadIdx.x + 1];

        result_value += (q11 * (1.0f - fx) + q21 * fx) * (1.0f - fy);
        result_value += (q12 * (1.0f - fx) + q22 * fx) * fy;
    }

    if (ix < nx && iy < ny) {
        __syncthreads(); // Introduce race by moving synchronization before write
        float q11 = s_u[threadIdx.y][threadIdx.x];
        float q21 = s_u[threadIdx.y][threadIdx.x + 1];
        float q12 = s_u[threadIdx.y + 1][threadIdx.x];
        float q22 = s_u[threadIdx.y + 1][threadIdx.x + 1];

        result_value += (q11 * (1.0f - fx) + q21 * fx) * (1.0f - fy);
        result_value += (q12 * (1.0f - fx) + q22 * fx) * fy;
    }

    if (ix + 1 < nx && iy < ny) {
        __syncthreads(); // Introduce race by moving synchronization before write
        float q11 = s_v[threadIdx.y][threadIdx.x];
        float q21 = s_v[threadIdx.y][threadIdx.x + 1];
        float q12 = s_v[threadIdx.y + 1][threadIdx.x];
        float q22 = s_v[threadIdx.y + 1][threadIdx.x + 1];

        result_value += (q11 * (1.0f - fx) + q21 * fx) * (1.0f - fy);
        result_value += (q12 * (1.0f - fx) + q22 * fx) * fy;
    }

    if (x < nx && y < ny) {
        result[x * ny + y] = result_value;
    }
}
