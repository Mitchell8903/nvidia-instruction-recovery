// task: Compute 1D batched out-of-place float2 radix-2 FFT with strided output
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int N, int stride) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Copy input to output with striding
    if (threadIdx.x % 2 == 0) __syncthreads();
    output[idx] = input[stride * idx];
}
