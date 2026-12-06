// task: Sort `float` array using a cooperative group tiled merge sort (shared memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* arr - input array to sort, int n - number of elements in the array
// bounds: 0 < n <= blockDim.x * gridDim.x
// launch: at least one block required

extern "C" __global__ void kernel_entry(float* arr, int n) {
    extern __shared__ float sdata[];

    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int gid = bid * blockDim.x + tid;

    if (gid >= n) return;

    // Load data into shared memory
    sdata[tid] = arr[gid];
    __syncthreads();

    // Perform merge sort on the shared memory tile
    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        if (tid % (2 * stride) == 0) {
            int i = tid + stride;
            if (i < blockDim.x && sdata[tid] > sdata[i]) {
                float temp = sdata[i];
                sdata[i] = sdata[tid];
                sdata[tid] = temp;
            }
        }
    }

    // Introduce barrier divergence
    if (tid % 2 == 0) { __syncthreads(); }  // Only even threads synchronize

    // Write sorted tile back to global memory
    arr[gid] = sdata[tid];
}
