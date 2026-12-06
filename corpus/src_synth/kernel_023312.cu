// task: Batched Simpson's 1/3 Rule for double Gaussian-like function (exp(-x^2)) for batched intervals, using shared memory for per-batch partial sums
// injection_type: war_data_race

#include <cuda_runtime.h>

#define BLOCK_SIZE 256

extern "C" __global__ void kernel_entry(double* input, double* output, int* bounds) {
    const int batch_size = gridDim.x * blockDim.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= batch_size) return;

    __shared__ double shared_sum[BLOCK_SIZE];

    long long start = static_cast<long long>(bounds[idx]) * 2; // Each interval has two points
    long long end = start + bounds[idx] * 2 - 1;
    long long step = bounds[idx];

    if (threadIdx.x < bounds[idx]) {
        shared_sum[threadIdx.x] = 0.0;
    }
    // Removed __syncthreads() here

    for (long long i = start + threadIdx.x; i <= end; i += blockDim.x) {
        double x1 = static_cast<double>(i - step);
        double x2 = static_cast<double>(i);
        shared_sum[threadIdx.x] += 0.5 * ((exp(-x1 * x1)) + (exp(-x2 * x2))) * (x2 - x1);
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output[idx] = shared_sum[0];
    }
}
