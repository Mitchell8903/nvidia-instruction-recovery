// task: Cardinality of a sorted long array (int64_t).
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: pointer to the sorted long array
// bounds: input points to a valid, non-empty array with at least one element
// launch: grid-stride loop with dynamic sharing, varying block sizes
extern "C" __global__ void kernel_entry(int64_t* input, int64_t* output) {
    extern __shared__ int64_t shared[];
    
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long n = gridDim.x * blockDim.x;

    if (idx >= n) return;

    shared[threadIdx.x] = input[idx];
    __syncthreads();

    for (long long stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride && idx + stride < n) {
            if (shared[threadIdx.x] == shared[threadIdx.x + stride]) {
                shared[threadIdx.x] = -1;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        int64_t count = 0;
        for (long long i = 0; i < blockDim.x; ++i) {
            if (shared[i] != -1) ++count;
        }
        output[blockIdx.x] = count;
    }
}
