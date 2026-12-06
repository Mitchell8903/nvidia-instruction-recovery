// task: Compute 1D IFFT for double2 using an iterative decomposition within a single kernel
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: pointer to the input data (double2), output: pointer to the output data (double2), N: size of the input array
// bounds: N must be a power of 2 and >= 16
// launch: gridDim.x * blockDim.x = N / 2, gridDim.y = 1, blockDim.x = power of 2, blockDim.y = 1
extern "C" __global__ void kernel_entry(double2* input, double2* output, int N) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    // Load data into shared memory
    __shared__ double2 sh_mem[16];
    sh_mem[tid] = input[bid];
    __syncthreads();

    // Iterative decomposition for IFFT
    for (int s = 1; s < N; s *= 2) {
        int j = bid ^ s;
        if (tid < s / 2) {  // Introduce barrier divergence here
            double2 t = sh_mem[j];
            t.x -= sh_mem[bid].x * cos(2.0 * M_PI * bid / (double)s);
            t.y -= sh_mem[bid].y * sin(2.0 * M_PI * bid / (double)s);
            sh_mem[j] = t;
        }
    }

    // Write back to global memory
    output[bid] = sh_mem[tid];
}
