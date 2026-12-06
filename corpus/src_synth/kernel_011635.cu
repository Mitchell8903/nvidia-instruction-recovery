// task: Reduction to max element of an int array with varying alignment
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data (input array), n (number of elements)
// bounds: 0 <= n <= INT_MAX, data is properly aligned
// launch: 1 block per row, 256 threads per block

extern "C" __global__ void kernel_entry(int* data, int n) {
    extern __shared__ int sdata[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i <= n) {  // Injected out-of-bounds read by changing '<' to '<='
        sdata[tid] = data[i];
    } else {
        sdata[tid] = INT_MIN;  // Initialize with the smallest possible value for int
    }

    __syncthreads();

    // Reduce max in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && i + s < n) {
            sdata[tid] = max(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        data[blockIdx.x] = sdata[0];
    }
}
