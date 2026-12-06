// task: Perform light transport simulation for subsurface scattering (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float calculateDistance(float x1, float y1, float z1, float x2, float y2, float z2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
}

__device__ float calculateSubsurfaceScattering(float distance, float subsurfaceCoefficient) {
    return subsurfaceCoefficient * expf(-distance / 0.5f);
}

extern "C" __global__ void kernel_entry(
    const float* positions,
    const float* subsurfaceCoefficients,
    float* output,
    int numPoints
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPoints) return;

    float x, y, z;
    float subsurfaceCoefficient;

    // Load data from global memory
    x = positions[idx * 3];
    y = positions[idx * 3 + 1];
    z = positions[idx * 3 + 2];
    subsurfaceCoefficient = subsurfaceCoefficients[idx];

    float result = 0.0f;
    for (int i = 0; i < numPoints; ++i) {
        if (idx != i) {
            float x2, y2, z2;
            // Load data from global memory
            x2 = positions[i * 3];
            y2 = positions[i * 3 + 1];
            z2 = positions[i * 3 + 2];

            float distance = calculateDistance(x, y, z, x2, y2, z2);
            result += calculateSubsurfaceScattering(distance, subsurfaceCoefficient); // Removed __syncthreads()
        }
    }

    // Store result in global memory
    output[idx] = result;
}
