// task: Reduction to find the K smallest values in a 1D int array (per block, then merge)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   arr - input array of integers, n - number of elements, k - number of smallest elements to find per block
// bounds: arr is not null, n >= 1, k <= n, k > 0
// launch: (n + blockDim.x - 1) / blockDim.x blocks, blockDim.x threads per block

extern "C" __global__ void kernel_entry(int* arr, int n, int k, int* result) {
    extern __shared__ int sdata[];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gsize = gridDim.x;

    // Load data into shared memory
    if (tid < n) {
        sdata[tid] = arr[bid * blockDim.x + tid];
    } else {
        sdata[tid] = INT_MAX; // Ensure out-of-bounds reads are invalid
    }
    __syncthreads();

    // Perform reduction to find the k smallest elements in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && tid + s < n) {
            if (sdata[tid] > sdata[tid + s]) {
                sdata[tid] = sdata[tid + s];
            }
        }
    }

    // Introduce barrier divergence
    if (tid % 2 == 0) { // Example condition based on thread index
        __syncthreads();
    }

    // Write the k smallest elements to global memory
    if (tid < k) {
        result[bid * k + tid] = sdata[tid];
    }
}
