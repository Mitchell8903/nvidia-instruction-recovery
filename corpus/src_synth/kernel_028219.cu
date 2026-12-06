// task: Compute average frame energy from a float power spectrum
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int frames) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= frames) return;

    float sum = 0.0f;
    for (int i = 0; i < 1024; ++i) { // Assuming fixed size of the power spectrum
        sum += input[idx * 1024 + i];
    }
    
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    output[idx] = sum / 1024.0f;
}
