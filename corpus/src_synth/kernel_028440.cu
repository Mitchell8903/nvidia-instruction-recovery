// task: Compute float dot product using texture memory for one input vector
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ result) {
    // args:   a - input vector 1, b - input vector 2, result - output dot product
    // bounds: Both vectors are of size N and N > 0
    // launch: Grid stride loop with N threads in total

    const int N = blockDim.x * gridDim.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    extern __shared__ float shared_a[];
    extern __shared__ float shared_b[];

    shared_a[threadIdx.x] = a[idx];
    // Removed __syncthreads();

    shared_b[threadIdx.x] = b[idx];

    __syncthreads();

    float sum = 0.0f;
    for (int i = 0; i < blockDim.x; ++i) {
        sum += shared_a[i] * shared_b[i];
    }

    __shared__ float partial_sums[32];
    int tid = threadIdx.x % warpSize;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sum += __shfl_xor_sync(0xFFFFFFFF, sum, s);
        }
        __syncthreads();
    }

    if (tid == 0) {
        partial_sums[blockIdx.x] = sum;
    }

    __syncthreads();

    int total_threads = blockDim.x * gridDim.x;
    for (int step = blockDim.x / warpSize; step > 0; step >>= 1) {
        if (blockIdx.x < step && threadIdx.x % warpSize == 0) {
            partial_sums[blockIdx.x] += partial_sums[blockIdx.x + step];
        }
        __syncthreads();
    }

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        result[0] = partial_sums[0];
    }
}
