// task: Spectral centroid calculation for `float` audio frame
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* audioFrame - input audio frame of size N
// bounds: N > 0, audioFrame is allocated and accessible on device
// launch: grid-stride loop with N blocks and 1 thread per block

__device__ float calculateSpectralCentroid(float* audioFrame, int N) {
    float sumFreq = 0.0f;
    float sumWeight = 0.0f;
    for (int i = 0; i < N; ++i) {
        float freq = static_cast<float>(i);
        float weight = audioFrame[i];
        sumFreq += freq * weight;
        sumWeight += weight;
    }
    return sumWeight > 0.0f ? sumFreq / sumWeight : 0.0f;
}

extern "C" __global__ void kernel_entry(float* audioFrame, int N, float* centroid) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < static_cast<long long>(N)) {
        centroid[index] = calculateSpectralCentroid(&audioFrame[index], N);
    }
}
