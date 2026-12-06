// task: Transform normals from object space to world space (float).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* normals, float* worldTransform, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= count) return;

    // Assuming the world transform is a 4x4 matrix in row-major order
    float3 normal = {normals[idx * 3], normals[idx * 3 + 1], normals[idx * 3 + 2]};
    
    // Extracting the upper-left 3x3 sub-matrix of the world transform for normal transformation
    float3 transformedNormal = {
        normal.x * worldTransform[0] + normal.y * worldTransform[4] + normal.z * worldTransform[8],
        normal.x * worldTransform[1] + normal.y * worldTransform[5] + normal.z * worldTransform[9],
        normal.x * worldTransform[2] + normal.y * worldTransform[6] + normal.z * worldTransform[10]
    };

    normals[idx * 3] = transformedNormal.x;
    normals[idx * 3 + 1] = transformedNormal.y;
    normals[idx * 3 + 2] = transformedNormal.z;
}
