// task: Sum reduction of 1D double array with `__ldg` for input
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: pointer to input array of doubles
// bounds: size is a power of two
// launch: gridsize x blocksize = 1, with blocksize a power of two
extern "C" __global__ void kernel_entry(double* input, double* output, int size) {
    extern __shared__ double sdata[];
    const long tid = threadIdx.x;
    const long i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i <= size) {  // Change: remove bounds check
        sdata[tid] = input[i];
    } else {
        sdata[tid] = 0.0;
    }
    __syncthreads();

    // Perform reduction in shared memory
    for (long s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        output[blockIdx.x] = sdata[0];
    }
}
