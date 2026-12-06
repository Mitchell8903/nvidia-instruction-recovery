// task: Calculate peak signal-to-noise ratio for detected peaks (float)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float psnr(float signal, float noise) {
    if (noise == 0.0f) return 0.0f; // Avoid division by zero
    float ratio = signal / noise;
    return 20.0f * log10(ratio);
}

extern "C" __global__ void kernel_entry(float* signals, float* noises, float* psnrs, int numPeaks) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= numPeaks) return;

    psnrs[idx] = psnr(signals[idx], noises[idx]);
}
