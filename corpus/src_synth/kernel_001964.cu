// task: Perform 1D out-of-place double2 split-radix FFT
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double2* input, double2* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    output[idx] = input[idx];
}
