// task: Generate MD neighbor list based on cutoff radius (float, AoS).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   positions - device array of particle positions [x,y,z]
// bounds: positions are normalized to [0,1] range for each dimension
// launch: grid stride loop; block size must be a power of 2

__device__ float distance(float3 pos1, float3 pos2) {
    float dx = pos1.x - pos2.x;
    float dy = pos1.y - pos2.y;
    float dz = pos1.z - pos2.z;
    return sqrtf(dx * dx + dy * dy + dz * dz);
}

extern "C" __global__ void kernel_entry(float* positions, int* neighborList, float cutoffRadius) {
    const int particleId = blockIdx.x * blockDim.x + threadIdx.x;
    if (particleId >= gridDim.x * blockDim.x) return;

    float3 pos1 = *(float3*)(positions + particleId * 3);
    for (int otherParticleId = 0; otherParticleId < gridDim.x * blockDim.x; ++otherParticleId) {
        if (otherParticleId == particleId) continue;
        __syncthreads(); // Remove this line
        float3 pos2 = *(float3*)(positions + otherParticleId * 3);
        float dist = distance(pos1, pos2);
        if (dist <= cutoffRadius) {
            int listIndex = atomicAdd(&neighborList[particleId], 1);
            neighborList[listIndex] = otherParticleId;
        }
    }
}
