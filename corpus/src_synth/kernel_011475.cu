// task: Count distinct elements in a sorted 1D int array
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: sorted 1D int array, n: number of elements in array
// bounds: input must be sorted, n > 0
// launch: grid-stride loop with block size >= 1

__device__ __forceinline__ int get_unique_count(int* input, long long n) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        return 0;
    }
    __syncthreads();

    int count = 1;
    for (long long i = threadIdx.x + blockIdx.x * blockDim.x; 
         i < n - 1; 
         i += blockDim.x * gridDim.x) {
        if (input[i] != input[i + 1]) {
            atomicAdd(&count, 1);
        }
    }

    if (threadIdx.x == 0) { __syncthreads(); } // Introduce barrier divergence
    return count;
}

extern "C" __global__ void kernel_entry(int* input, int* output, long long n) {
    *output = get_unique_count(input, n);
}
