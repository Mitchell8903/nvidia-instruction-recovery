// task: Linear search `char` array for a specific character, return first index
// injection_type: safe

#include <cuda_runtime.h>

// args:   char* data - input array to search
// bounds: 0 <= len <= 1024
// launch: blockDim.x = 1; gridDim.x * blockDim.x >= len

extern "C" __global__ void kernel_entry(const char* data, int len, char target, int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len && data[idx] == target) {
        *result = idx;
        __syncthreads();
        return;
    }
}

__device__ void safe_store(int* ptr, int value) {
    *ptr = value;
}
