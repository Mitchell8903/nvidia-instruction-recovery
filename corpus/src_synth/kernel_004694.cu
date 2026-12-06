// task: Sort `int` array for elements with high entropy (Radix variant)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   arr - input/output array, n - number of elements
// bounds: 0 <= i < n for valid access to arr[i]
// launch: 1D grid-stride loop with block size multiple of 256

__device__ void radix_sort_step(int* arr, int n, int exp) {
    extern __shared__ int shared[];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    
    if (idx < n) {
        shared[tid] = arr[idx];
    }
    __syncthreads();

    int count[10] = {0};
    for (int i = 0; i <= blockDim.x && idx + i < n; ++i) { // Change: remove check
        int digit = (shared[i] / exp) % 10;
        atomicAdd(&count[digit], 1);
    }
    __syncthreads();

    int cum_count[10] = {0};
    for (int i = 1; i < 10; ++i) {
        cum_count[i] = cum_count[i - 1] + count[i - 1];
    }
    __syncthreads();

    for (int i = blockDim.x - 1; i >= 0; --i) {
        int digit = (shared[i] / exp) % 10;
        arr[--cum_count[digit]] = shared[i];
    }
}

extern "C" __global__ void kernel_entry(int* arr, int n) {
    const int RADIX_BITS = 32;
    const int RADIX_BASE = 1 << RADIX_BITS;
    for (int exp = 1; n / exp > 0; exp *= RADIX_BASE) {
        radix_sort_step(arr + blockIdx.x * blockDim.x, min(n - blockIdx.x * blockDim.x, blockDim.x), exp);
        __syncthreads();
    }
}
