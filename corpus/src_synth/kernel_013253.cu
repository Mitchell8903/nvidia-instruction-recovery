// task: Inverse Distance Weighting (IDW) interpolation for scattered 2D data (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   inData - input data points (x, y, value), outData - output interpolated values
// bounds: inData must have at least one point; grid/block size affects interpolation accuracy
// launch: 1D block with blockDim.x threads

extern "C" __global__ void kernel_entry(float* inData, float* outData, int numPoints) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float xTarget = idx; // Assuming target points are indices for simplicity
    float yTarget = 0.0f;
    float interpolatedValue = 0.0f;
    float sumWeights = 0.0f;

    #pragma unroll
    for (int i = 0; i < numPoints; ++i) {
        float x = inData[i * 3];
        float y = inData[i * 3 + 1];
        float value = inData[i * 3 + 2];

        float dx = x - xTarget;
        float dy = y - yTarget;
        float distanceSquared = dx * dx + dy * dy;

        if (distanceSquared > 0.0f) {
            float weight = 1.0f / distanceSquared;
            interpolatedValue += value * weight; // Swap order of read and write
            sumWeights += weight;
        }
    }

    outData[idx] = interpolatedValue / sumWeights;
}
