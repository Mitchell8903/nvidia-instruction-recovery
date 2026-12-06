// task: Spectral flux calculation for two `float` audio frames
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* frame1, float* frame2, float* output, int length) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    // Calculate the spectral flux
    float flux = 0.0f;
    for (int i = 1; i < length; ++i) {
        flux += abs(frame2[idx + i] - frame1[idx + i]);
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    output[idx] = flux;
}
