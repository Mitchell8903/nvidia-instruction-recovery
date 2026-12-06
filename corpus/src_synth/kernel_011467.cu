// task: Count occurrences of a specific int value in an array
// injection_type: safe

#include <cuda_runtime.h>

__device__ __forceinline__ void countOccurrences(int* input, int target, int size, int* result) {
    extern __shared__ int shared_count[];
    
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= static_cast<long long>(size)) return;
    
    int value = input[tid];
    int local_count = (value == target);
    
    shared_count[threadIdx.x] = local_count;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && threadIdx.x + s < static_cast<unsigned int>(blockDim.x)) {
            shared_count[threadIdx.x] += shared_count[threadIdx.x + s];
        }
        __syncthreads();
    }
    
    if (threadIdx.x == 0) {
        atomicAdd(result, shared_count[0]);
    }
}

extern "C" __global__ void kernel_entry(int* input, int target, int size, int* result) {
    countOccurrences(input, target, size, result);
}
