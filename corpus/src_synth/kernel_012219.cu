// task: Union of two sorted int arrays, writing results to device memory with cache hints.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   a1 - first sorted array, n1 - number of elements in a1
// bounds: a1 is sorted and contains n1 integers
// launch: grid size = ceil(n1/256), block size = 256
extern "C" __global__ void kernel_entry(int* a1, int n1) {
    extern __shared__ int s_a[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n1) { // Out-of-bounds READ: changed '<' to '<='
        s_a[threadIdx.x] = a1[idx];
    } else {
        s_a[threadIdx.x] = INT_MAX; // sentinel value
    }

    __syncthreads();

    int out_idx = blockIdx.x * blockDim.x / 2 + threadIdx.x;
    if (out_idx < n1) {
        if (s_a[2 * threadIdx.x] <= s_a[2 * threadIdx.x + 1]) {
            a1[out_idx] = s_a[2 * threadIdx.x];
        } else {
            a1[out_idx] = s_a[2 * threadIdx.x + 1];
        }
    }
}
