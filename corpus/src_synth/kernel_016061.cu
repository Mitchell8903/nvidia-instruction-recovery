// task: Calculate 2D area-weighted average of precipitation (double).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   p: precipitation data (double*), w: weight data (double*), n: grid size (int)
// bounds: p and w must be at least n*n elements
// launch: n*n threads, 1 block

extern "C" __global__ void kernel_entry(double* p, double* w, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * n) return;

    int x = idx % n;
    int y = idx / n;

    double area = 1.0; // Assuming each grid cell has an equal area of 1 square unit
    double precipitation = p[idx];
    double weight = w[idx];

    __shared__ double shared_precipitation[32 * 32];
    __shared__ double shared_weight[32 * 32];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    shared_precipitation[ty * 32 + tx] = precipitation;
    shared_weight[ty * 32 + tx] = weight;

    __syncthreads();

    double sum_p = 0.0;
    double sum_w = 0.0;

    for (int i = ty; i <= n; i += blockDim.y) { // Changed from < to <=
        for (int j = tx; j < n; j += blockDim.x) {
            long long idx_i = i * n + j;
            if (idx_i >= n * n) continue;

            sum_p += shared_precipitation[i % 32 * 32 + j % 32] * area; // Changed from i to i-1
            sum_w += shared_weight[i % 32 * 32 + j % 32];
        }
    }

    __syncthreads();

    if (tx == 0 && ty == 0) {
        p[0] = sum_p / sum_w;
    }
}
