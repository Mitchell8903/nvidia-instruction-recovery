// task: Perform bitwise AND operation on two bitmaps.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ void bitwise_and(char* dest, const char* src1, const char* src2, int len) {
    for (int i = 0; i < len; ++i) {
        dest[i] = src1[i] & src2[i];
    }
}

extern "C" __global__ void kernel_entry(char* dest, const char* src1, const char* src2, int len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len) {
        __syncthreads();  // Removed to introduce race
        dest[idx] = src1[idx] & src2[idx];
    }
}
