// task: Update vertex weights for mesh deformation (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float calculateWeight(float distance) {
    return max(0.0f, 1.0f - distance * distance);
}

extern "C" __global__ void kernel_entry(
    const float* vertices,
    const float* weights,
    float* updatedWeights,
    int numVertices,
    float deformationFactor
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numVertices) return;

    float vertex[3];
    vertex[0] = vertices[idx * 3];
    vertex[1] = vertices[idx * 3 + 1];
    vertex[2] = vertices[idx * 3 + 2];

    float weight = weights[idx];
    updatedWeights[idx] = calculateWeight(weight) * deformationFactor; // Removed __syncthreads() here
    float newWeight = updatedWeights[idx]; // Moved read after write

    __syncthreads();
}
