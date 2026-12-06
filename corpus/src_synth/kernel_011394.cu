// task: Max reduction of 1D int array
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   inputArray - pointer to the input array; n - number of elements in the array
// bounds: n must be positive and grid/block sizes must be appropriate for the reduction
// launch: any valid CUDA launch configuration for a 1D reduction

extern "C" __global__ void kernel_entry(int* inputArray, int n) {
    extern __shared__ int sharedData[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i <= n) {  // Vulnerability: change '<' to '<='
        sharedData[tid] = inputArray[i];
    } else {
        sharedData[tid] = 0; // Initialize with zero for out-of-bounds indices
    }
    __syncthreads();

    // Perform reduction in shared memory
    int s = blockDim.x / 2;
    while (s > 0) {
        if (tid < s) {
            sharedData[tid] += sharedData[tid + s];
        }
        __syncthreads();
        s >>= 1;
    }

    // Write result for this block to global memory
    if (tid == 0) {
        inputArray[blockIdx.x] = sharedData[0];
    }
}
