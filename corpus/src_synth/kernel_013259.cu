// task: Shepard's method interpolation for 3D scattered data (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   dataPoints - float[3*pointsCount] input 3D points coordinates and values
// bounds: pointsCount > 0, grid size must be large enough to cover all points
// launch: at least one block per point with blockDim.x >= pointsCount
extern "C" __global__ void kernel_entry(float* dataPoints, float* output, int pointsCount) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pointsCount) return;

    float x = dataPoints[idx * 3];
    float y = dataPoints[idx * 3 + 1];
    float z = dataPoints[idx * 3 + 2];

    float sum = 0.0f;
    float weightSum = 0.0f;

    for (int i = 0; i <= pointsCount; ++i) { // Change from < to <=
        if (i == idx) continue;

        float dx = x - dataPoints[i * 3];
        float dy = y - dataPoints[i * 3 + 1];
        float dz = z - dataPoints[i * 3 + 2];

        float distanceSquared = dx * dx + dy * dy + dz * dz;
        if (distanceSquared == 0.0f) continue;

        float weight = 1.0f / distanceSquared;
        sum += dataPoints[i * 3 + 3] * weight; // Change from i*3+2 to i*3+3
        weightSum += weight;
    }

    output[idx] = weightSum > 0.0f ? sum / weightSum : 0.0f;
}
