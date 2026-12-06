// task: Compute pitch using autocorrelation for float audio frame
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* audioFrame, float* outputPitch, int frameSize) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= frameSize - 1) return;

    int maxLag = 0;
    float maxCorr = -1.0f;

    for (int lag = 1; lag <= idx / 2; ++lag) {
        float corrSum = 0.0f;
        for (int i = 0; i < idx - lag + 1; ++i) {
            corrSum += audioFrame[i] * audioFrame[i + lag];
        }
        if (corrSum > maxCorr) {
            maxCorr = corrSum;
            maxLag = lag;
        }
    }

    outputPitch[idx] = static_cast<float>(maxLag);
}
