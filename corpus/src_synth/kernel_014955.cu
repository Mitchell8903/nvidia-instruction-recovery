// task: Determine particle-material intersection points (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* particles, float* materials, int* intersections, int particleCount, int materialCount) {
    const int particleId = blockIdx.x * blockDim.x + threadIdx.x;
    if (particleId >= particleCount) return;

    for (int materialId = 0; materialId < materialCount; ++materialId) {
        float particle = particles[particleId];
        float material = materials[materialId];

        // Calculate intersection point
        float intersection = particle * material;

        __syncthreads(); // Remove this barrier to introduce WAR race

        // Bounds check and store intersection
        if (intersection >= 0.0f && intersection <= 1.0f) {
            intersections[particleId * materialCount + materialId] = __float_as_int(intersection);
        }
    }
}
