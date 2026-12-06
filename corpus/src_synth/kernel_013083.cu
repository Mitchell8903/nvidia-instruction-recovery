// task: Global max reduction of int32 vector using `std::reduce` cooperative group primitive
// injection_type: safe

#include <cuda_runtime.h>

// args:   arr: input array; n: number of elements in arr
// bounds: 0 <= n <= 2^31 - 1
// launch: gridDim.x * blockDim.x >= n, blockDim.x > 1

extern "C" __global__ void kernel_entry(int* arr, int n) {
    extern __shared__ int sdata[];

    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < n) {
        sdata[tid] = arr[i];
    } else {
        sdata[tid] = INT_MIN; // Initialize with a small value
    }
    __syncthreads();

    // Perform reduction in shared memory
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = max(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    // Write result for block to global memory
    if (tid == 0) {
        arr[blockIdx.x] = sdata[0];
    }
}
