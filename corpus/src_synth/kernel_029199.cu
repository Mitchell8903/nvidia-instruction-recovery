// task: Apply a custom non-linear deformation to point cloud (float3, using control points and RBFs)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   points - input point cloud, controlPoints - control points, rbfCoefficients - RBF coefficients
// bounds: points and controlPoints are non-empty arrays, rbfCoefficients has the correct size for the RBF basis
// launch: 1 block with grid stride loop over points

extern "C" __global__ void kernel_entry(float3* points, float3* controlPoints, float* rbfCoefficients, int numPoints, int numControlPoints) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < numPoints) {
        float3 point = points[idx];
        float deformation = 0.0f;
        
        for (int i = 0; i < numControlPoints; ++i) {
            float3 controlPoint = controlPoints[i];
            float distance = sqrt(point.x * point.x + point.y * point.y + point.z * point.z);
            
            if (distance > 0.0f) {
                deformation += rbfCoefficients[i] * exp(-distance * distance);
            }
        }

        __syncthreads(); // Missing sync here

        points[idx].x += deformation;
        points[idx].y += deformation;
        points[idx].z += deformation;
    }
}
