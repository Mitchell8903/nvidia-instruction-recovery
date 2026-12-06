// task: Perform 1D convolution of double arrays using FFT-based element-wise product
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in1: pointer to input array 1 (double)
// bounds: in1 must be at least N elements long
// launch: gridDim.x * blockDim.x >= N, blockDim.x must be a power of two

extern "C" __global__ void kernel_entry(double* in1, double* out) {
    const int N = blockDim.x << 1;
    __shared__ double shared[256];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;

    // Load input data into shared memory
    if (i < N) {
        shared[tid] = in1[i];
    }
    __syncthreads();

    // Perform FFT-based convolution using element-wise product
    for (int s = 1; s < N; s <<= 1) {
        double a = shared[tid];
        double b = shared[tid + s];
        shared[tid] = a * cos(s * M_PI / N) - b * sin(s * M_PI / N);
        shared[tid + s] = a * sin(s * M_PI / N) + b * cos(s * M_PI / N);
        __syncthreads();
    }

    // Store the result
    if (i <= N) {  // Out-of-bounds write vulnerability
        out[i] = shared[tid];
    }
}
