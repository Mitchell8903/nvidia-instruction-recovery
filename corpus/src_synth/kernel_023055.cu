// task: Evaluate swarm diversity (float) by computing average particle distance from gBest.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* pos - particle positions, float* gbPos - global best position, int numParticles - number of particles
// bounds: pos and gbPos are aligned on 16-byte boundaries, numParticles > 0
// launch: min(128, numParticles) threads per block

__device__ float distance(float3 a, float3 b) {
    return sqrtf((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
}

extern "C" __global__ void kernel_entry(float* pos, float3 gbPos, int numParticles) {
    extern __shared__ float localDist[];
    const int idx = threadIdx.x;
    if (idx >= numParticles) return;

    float3 p = {pos[idx * 3], pos[idx * 3 + 1], pos[idx * 3 + 2]};
    localDist[idx] = distance(p, gbPos);
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (idx < s) {
            localDist[idx] += localDist[idx + s];
        }
    }

    __syncthreads();

    if (idx == 0) pos[blockIdx.x * blockDim.x] = localDist[0] / numParticles;
}
