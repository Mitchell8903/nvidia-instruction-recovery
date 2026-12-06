// task: Reduction of bitwise NAND for 1D `unsigned int` array
// injection_type: safe

#include <cuda_runtime.h>

// args:   data - input array of unsigned ints, n - number of elements in the array
// bounds: n >= 1
// launch: threads per block = 256, blocks per grid = (n + 255) / 256

__device__ unsigned int reduce_nand(unsigned int a, unsigned int b) {
    return ~(a & b);
}

extern "C" __global__ void kernel_entry(unsigned int* data, unsigned int n) {
    extern __shared__ unsigned int sdata[];

    // Load data into shared memory
    long long tid = threadIdx.x;
    if (tid < n) {
        sdata[tid] = data[tid];
    }
    __syncthreads();

    // Perform reduction in shared memory
    for (long long s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = reduce_nand(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        data[blockIdx.x] = sdata[0];
    }
}
