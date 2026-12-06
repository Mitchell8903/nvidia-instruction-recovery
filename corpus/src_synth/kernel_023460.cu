// task: 2D Simpson's 1/3 Rule for double 2D Gaussian (exp(-(x^2+y^2))) on a grid with shared memory reduction with explicit L1 cache hints
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x0, y0, h, n - grid bounds and step size; output - result pointer
// bounds: 0 <= x0, y0 < 2^31, 0 < h < 1, n >= 2
// launch: (n+1)/2 x (n+1)/2, no padding

__device__ __forceinline__ float gaussian(float x, float y) {
    return exp(-(x * x + y * y));
}

extern "C" __global__ void kernel_entry(float x0, float y0, float h, int n, float* output) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i > n || j > n) return;

    __shared__ float cache[16][16];

    float sum = 0.0f;
    for (int k = 0; k <= i; ++k) {
        for (int l = 0; l <= j; ++l) {
            float x = x0 + k * h;
            float y = y0 + l * h;
            sum += gaussian(x, y);
        }
    }

    cache[threadIdx.y][threadIdx.x] = sum; // WAW race introduced here
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            cache[threadIdx.y][threadIdx.x] += cache[threadIdx.y][threadIdx.x + s];
        }
        __syncthreads();
    }

    for (int s = blockDim.y / 2; s > 0; s /= 2) {
        if (threadIdx.y < s) {
            cache[threadIdx.y][threadIdx.x] += cache[threadIdx.y + s][threadIdx.x];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        output[blockIdx.x * blockDim.x + blockIdx.y] = cache[0][0];
    }
}
