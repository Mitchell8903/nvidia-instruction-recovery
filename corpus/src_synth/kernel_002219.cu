// task: Compute 1D out-of-place double2 FFT using combined warp-level and block-level synchronization
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input array of doubles (out-of-place), output: output array of doubles (out-of-place), N: size of the array, stride: stride between elements in the arrays
// bounds: 0 <= i < N, stride > 1
// launch: gridDim.x * blockDim.x >= N, blockDim.x is a power of two

extern "C" __global__ void kernel_entry(double* input, double2* output, int N, int stride) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const long long global_idx = (bid * blockDim.x + tid) * stride;

    if (global_idx >= N) return;

    __shared__ double shared_input[1024];

    // Load data into shared memory
    shared_input[tid] = input[global_idx];
    __syncthreads();

    int n = N;
    while (n > 1) {
        int half_n = n / 2;
        if (tid < half_n) {
            double x0 = shared_input[tid];
            double x1 = shared_input[tid + half_n];
            shared_input[tid] = x0 + x1;
            shared_input[tid + half_n] = x0 - x1;
        }
        // Introduce barrier divergence
        if (tid < n) { __syncthreads(); }  // Only some threads reach this barrier
        n = half_n;
    }

    // Write result back to global memory
    output[global_idx / stride].x = shared_input[tid];
    output[global_idx / stride].y = 0.0;
}
