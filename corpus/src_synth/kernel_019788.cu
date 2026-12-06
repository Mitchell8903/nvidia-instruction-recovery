// task: Compute pose graph optimization terms (float, relative pose errors).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   inPoses: array of poses [float4], inErrors: array of errors [float4]
// bounds: 0 <= idx < numPoses, numPoses is multiple of blockDim.x
// launch: gridDim.x * blockDim.x = numPoses

__device__ float computeRelativePoseError(float4 pose1, float4 pose2) {
    // Simplified relative pose error calculation
    float dx = pose1.x - pose2.x;
    float dy = pose1.y - pose2.y;
    float dz = pose1.z - pose2.z;
    return sqrtf(dx * dx + dy * dy + dz * dz);
}

extern "C" __global__ void kernel_entry(float* inPoses, float* inErrors) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < gridDim.x * blockDim.x) {
        float4 pose1 = ((float4*)inPoses)[2 * idx];
        float4 pose2 = ((float4*)inPoses)[2 * idx + 1];

        float error = computeRelativePoseError(pose1, pose2);
        ((float*)inErrors)[idx + 1] = error; // OOB write
    }
}
