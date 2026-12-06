// task: Project int32 column and count non-NULL values.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* data, int* count_non_null, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ int shared_count[256];
    if (threadIdx.x < 256) shared_count[threadIdx.x] = 0;
    __syncthreads();

    if (data[idx] != INT_MIN) {
        atomicAdd(&shared_count[threadIdx.x % 256], 1);
    }
    __syncthreads();

    int block_total = 0;
    for (int offset = 1; offset < 256; offset *= 2) {
        if (threadIdx.x + offset < 256) {
            shared_count[threadIdx.x] += shared_count[threadIdx.x + offset];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(count_non_null, block_total);
    }
}
