// task: Calculate global bounding sphere of all particles (float center, float radius).
// injection_type: war_data_race

// args:   centers - pointer to array of particle centers, radii - pointer to array of particle radii, numParticles - number of particles
// bounds: none
// launch: grid-stride loop over particles

#include <cuda_runtime.h>

__device__ float distanceSquared(float3 a, float3 b) {
    return (a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z);
}

extern "C" __global__ void kernel_entry(float* centers, float* radii, int numParticles, float3* outCenter, float* outRadius) {
    long long particleId = blockIdx.x * blockDim.x + threadIdx.x;
    if (particleId >= numParticles) return;

    float4 center = *(float4*)&centers[particleId * 3];
    float radius = radii[particleId];

    float xMin = center.x - radius;
    float yMin = center.y - radius;
    float zMin = center.z - radius;
    float xMax = center.x + radius;
    float yMax = center.y + radius;
    float zMax = center.z + radius;

    __shared__ float4 sharedCenter;
    __shared__ float sharedRadius;

    if (threadIdx.x == 0) {
        sharedCenter = make_float4(xMin, yMin, zMin, 1.0f);
        sharedRadius = xMax - xMin;
    }
    // Remove the __syncthreads() here
    outCenter[particleId] = make_float3(sharedCenter.x + sharedCenter.w * threadIdx.x, sharedCenter.y + sharedCenter.w * threadIdx.y, sharedCenter.z + sharedCenter.w * threadIdx.z);
    outRadius[particleId] = sharedRadius;
}
