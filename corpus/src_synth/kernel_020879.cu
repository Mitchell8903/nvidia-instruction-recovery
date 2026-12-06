// task: Tensor element-wise bitwise AND (int32)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ void bitwise_and(int32_t* __restrict__ a, int32_t* __restrict__ b, int32_t* __restrict__ c, long long size) {
    for (long long idx = blockIdx.x * blockDim.x + threadIdx.x; idx < size; idx += blockDim.x * gridDim.x) {
        c[idx] = a[idx] & b[idx];
    }
}

extern "C" __global__ void kernel_entry(int32_t* A, int32_t* B, int32_t* C, long long N) {
    // Introduce the race by removing the synchronization barrier
    bitwise_and(A, B, C, N);
}
