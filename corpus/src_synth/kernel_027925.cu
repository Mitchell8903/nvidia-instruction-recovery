// task: Convert magnitude and phase to complex numbers (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float2 cmplxf(float mag, float phase) {
    return make_float2(mag * cosf(phase), mag * sinf(phase));
}

extern "C" __global__ void kernel_entry(float* magnitudes, float* phases, float2* results, int count) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= count) {
        return;
    }
    
    if (threadIdx.x < 32) { // Introduce barrier divergence
        __syncthreads();
    }
    
    float2 result = cmplxf(magnitudes[idx], phases[idx]);
    results[idx] = result;
}
