// task: General: Compute sum of squared differences (SSD) for `int8` vectors
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int8_t* a, int8_t* b, int len, int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) return;

    int sum = 0;
    for (long long i = 0; i < len; ++i) {
        int diff = a[i] - b[i];
        sum += diff * diff;
    }
    __shared__ int shared_sum[256];
    shared_sum[threadIdx.x] = sum;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(result, shared_sum[0]);
    }
}
