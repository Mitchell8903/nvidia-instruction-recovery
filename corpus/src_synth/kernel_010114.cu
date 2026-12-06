// task: Sort simulated portfolio returns (float) within a block using shared memory for quickselect for VaR.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   returns - float array of portfolio returns, n - int number of returns
// bounds: 0 <= i < n for all valid indices i, n > 0
// launch: grid-stride loop with block size up to 128

extern "C" __global__ void kernel_entry(float* returns, int n) {
    extern __shared__ float shared[];
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // Load data into shared memory
    if (tid < n) {
        shared[tid] = returns[tid];
    }
    __syncthreads();

    // Perform quickselect to find the k-th smallest element (k=n/2)
    for (int stride = 1; stride <= tid; stride <<= 1) {
        int partner = tid ^ stride;
        if (partner < n) {
            if (shared[tid] > shared[partner]) {
                float temp = shared[tid];
                shared[tid] = shared[partner];
                shared[partner] = temp;
            }
        }
        __syncthreads();
    }

    // Write the result back to global memory
    returns[bid * blockDim.x + tid] = shared[n / 2]; // WAW race introduced here
}
