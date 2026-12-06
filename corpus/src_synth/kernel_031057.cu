// task: Compute signal-to-noise ratio (SNR) for a trace, single precision, shared memory reduction
// injection_type: safe

#include <cuda_runtime.h>

__device__ float computeSNR(float* signal, float* noise, int length) {
    float signalSum = 0.0f;
    float noiseSum = 0.0f;
    
    for (int i = threadIdx.x; i < length; i += blockDim.x) {
        signalSum += signal[i];
        noiseSum += noise[i];
    }
    
    __syncthreads();
    
    if (threadIdx.x == 0) {
        float totalSignal = 0.0f;
        float totalNoise = 0.0f;
        
        for (int i = 0; i < blockDim.x; ++i) {
            totalSignal += signalSum;
            totalNoise += noiseSum;
        }
        
        __syncthreads();
        
        return totalSignal > 0.0f ? totalSignal / totalNoise : -1.0f;
    }
    
    return -1.0f;
}

extern "C" __global__ void kernel_entry(float* signal, float* noise, int length) {
    if (blockIdx.x * blockDim.x + threadIdx.x < length) {
        float snr = computeSNR(signal, noise, length);
        // Store SNR in a global or shared memory location for further processing
    }
}
