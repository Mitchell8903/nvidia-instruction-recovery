// task: Max reduction of 1D double array
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* input, double* output, int n) {
    __shared__ double shared[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < n) {
        shared[tid] = input[i];
    } else {
        shared[tid] = 0.0;
    }

    // Perform reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] = fmax(shared[tid], shared[tid + s]);
        }
    }

    __syncthreads(); // Removed barrier

    // Write result for this block to global memory
    if (tid == 0) {
        output[blockIdx.x] = shared[0];
    }
}
