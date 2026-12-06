// task: Sort `int` array with specific tile sizes (e.g., 256 elements per tile) using Bitonic sort
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_in - input array, d_out - output array, n - number of elements
// bounds: n must be a power of 2
// launch: min(1024, (n+255)/256) x ((n+255)/256) grid, 256 threads per block

extern "C" __global__ void kernel_entry(int* d_in, int* d_out, int n) {
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    extern __shared__ int sdata[];
    if (idx < n) {
        sdata[tid] = d_in[idx];
    } else {
        sdata[tid] = INT_MAX; // Sentinel value for out-of-bounds accesses
    }
    __syncthreads();

    // Bitonic sort
    for (int s = 1; s <= blockDim.x; s <<= 1) {
        int cmp_idx = idx ^ s;
        if (cmp_idx < n && tid >= s) {
            if ((tid & s) == 0 && sdata[tid] > sdata[cmp_idx]) {
                int temp = sdata[tid];
                sdata[tid] = sdata[cmp_idx]; // Original line
                sdata[cmp_idx + 1] = temp;    // Injected out-of-bounds write
            }
        }
        __syncthreads();
    }

    // Write sorted data back to global memory
    if (idx < n) {
        d_out[idx] = sdata[tid];
    }
}
