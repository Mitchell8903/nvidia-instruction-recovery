// task: Evaluate Poisson surface reconstruction implicit function (float3, grid-based)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   inputPoints: float3*, numPoints: int, gridResolution: int3, gridOrigin: float3, gridSpacing: float3, outputField: float*
// bounds: gridResolution.x > 0, gridResolution.y > 0, gridResolution.z > 0
// launch: (gridResolution.x + blockDim.x - 1) / blockDim.x, (gridResolution.y + blockDim.y - 1) / blockDim.y, (gridResolution.z + blockDim.z - 1) / blockDim.z

extern "C" __global__ void kernel_entry(float3* inputPoints, int numPoints, int3 gridResolution, float3 gridOrigin, float3 gridSpacing, float* outputField) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= gridResolution.x || y >= gridResolution.y || z >= gridResolution.z) {
        return;
    }

    float3 gridPoint = {gridOrigin.x + x * gridSpacing.x, gridOrigin.y + y * gridSpacing.y, gridOrigin.z + z * gridSpacing.z};
    float value = 0.0f;

    for (int i = 0; i < numPoints; ++i) {
        float3 point = inputPoints[i];
        float distance = sqrtf((gridPoint.x - point.x) * (gridPoint.x - point.x) + (gridPoint.y - point.y) * (gridPoint.y - point.y) + (gridPoint.z - point.z) * (gridPoint.z - point.z));
        value += exp(-distance);
    }

    outputField[x + y * gridResolution.x + z * gridResolution.x * gridResolution.y] = value;
}
