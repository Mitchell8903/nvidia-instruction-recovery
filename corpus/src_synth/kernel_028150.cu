// task: Apply Hanning window with coefficients from shared memory (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, float* hanning, int width) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width) return;

    __shared__ float sh_hanning[256];
    if (threadIdx.x < 256) {
        sh_hanning[threadIdx.x] = hanning[threadIdx.x];
    }
    __syncthreads();

    output[idx] = input[idx] * sh_hanning[idx % 256];
}
