// task: Update velocity field from pressure gradient (staggered grid, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   u: x-component of velocity field [in/out]
//         v: y-component of velocity field [in/out]
//         p: pressure field [in]
// bounds: grid indices (i, j) range from 1 to N-2 in both dimensions
// launch: N*N threads, block size (32, 32)

__device__ float interpolate(float* arr, int i, int j, int stride) {
    return arr[(j - 1) * stride + i - 1] +
           arr[(j - 1) * stride + i] +
           arr[(j - 1) * stride + i + 1] +
           arr[j * stride + i - 1] +
           arr[j * stride + i] +
           arr[j * stride + i + 1] +
           arr[(j + 1) * stride + i - 1] +
           arr[(j + 1) * stride + i] +
           arr[(j + 1) * stride + i + 1];
}

extern "C" __global__ void kernel_entry(float* u, float* v, const float* p, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;

    if (i >= N - 1 || j >= N - 1) return; // Boundary check

    __shared__ float ps[32][32];
    ps[threadIdx.y][threadIdx.x] = p[(j - 1) * N + i - 1] +
                                     p[(j - 1) * N + i] +
                                     p[(j - 1) * N + i + 1] +
                                     p[j * N + i - 1] +
                                     p[j * N + i] +
                                     p[j * N + i + 1] +
                                     p[(j + 1) * N + i - 1] +
                                     p[(j + 1) * N + i] +
                                     p[(j + 1) * N + i + 1];
    // Removed __syncthreads() to introduce WAR data race

    float dpdx = (ps[threadIdx.y][threadIdx.x + 1] - ps[threadIdx.y][threadIdx.x - 1]) / 2.0f;
    float dpdy = (ps[threadIdx.y + 1][threadIdx.x] - ps[threadIdx.y - 1][threadIdx.x]) / 2.0f;

    u[(j - 1) * N + i - 1] -= dpdx * 0.5f; // Swap order of read and write
    v[(j - 1) * N + i - 1] -= dpdy * 0.5f;
}
