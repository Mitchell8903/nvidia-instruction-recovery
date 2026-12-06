// task: Suffix array construction step (int, partial sort)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   text - input array of integers, len - length of the array
// bounds: 0 <= i < len for all accesses
// launch: grid-stride loop with block size that fits in shared memory

__device__ void swap(int &a, int &b) {
    int temp = a;
    a = b;
    b = temp;
}

extern "C" __global__ void kernel_entry(int *text, int len, int *suffixArray, int k) {
    extern __shared__ int shared[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) return;

    // Load data into shared memory
    shared[threadIdx.x] = text[idx];
    __syncthreads();

    // Perform partial sort in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && idx + threadIdx.x + s <= len) { // Change "<" to "<="
            if (shared[threadIdx.x] > shared[threadIdx.x + s]) {
                swap(shared[threadIdx.x], shared[threadIdx.x + s]);
            }
        }
        __syncthreads();
    }

    // Write sorted data back to global memory
    if (threadIdx.x == 0) {
        suffixArray[blockIdx.x * blockDim.x] = idx;
    }
}
