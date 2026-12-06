// task: Compute int32 global prefix sum using cooperative groups for multi-block synchronization.
// injection_type: safe

#include <cuda_runtime.h>
extern "C" __global__ void kernel_entry(int* input, int* output, int n) {
    // args:   input - array of integers to be processed, output - array to store prefix sum, n - number of elements in the array
    // bounds: 0 <= n < 1 << 24 (n is less than 16MB for single block)
    // launch: grid stride loop with multiple blocks

    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int gid = blockDim.x * bid + tid;

    if (gid >= n) {
        return;
    }

    __shared__ int sdata[256];
    sdata[tid] = input[gid];
    __syncthreads();

    for (int s = 1; s < blockDim.x; s *= 2) {
        if (tid + s < blockDim.x) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    int offset = blockDim.x / 2;
    while (offset > 0) {
        if (tid < offset) {
            sdata[tid] += sdata[tid + offset];
        }
        __syncthreads();
        offset >>= 1;
    }

    output[gid] = sdata[tid];

    if (gid == 0) {
        output[0] = 0; // Reset the first element of output to 0 for prefix sum
    }
}
