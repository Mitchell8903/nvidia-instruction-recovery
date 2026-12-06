// task: Find minimum `int` value with `__ldg` for L2 cache hint
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ int atomic_min(int* addr, int val) {
    return atomicMin(addr, val);
}

extern "C" __global__ void kernel_entry(int* input, int* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        int value = input[idx];
        // Removed the synchronization barrier
        output[idx] = atomic_min(input, value);
    }
}
