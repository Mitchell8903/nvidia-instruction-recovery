// task: Calculate the average coordination number of atoms (float, neighbor list).
// injection_type: divergent_thread

// args:   nAtoms: number of atoms (int)
// bounds: nAtoms > 0
// launch: grid-stride loop over atoms

#include <cuda_runtime.h>

__device__ float distance(float3 a, float3 b) {
    float dx = a.x - b.x;
    float dy = a.y - b.y;
    float dz = a.z - b.z;
    return sqrtf(dx * dx + dy * dy + dz * dz);
}

extern "C" __global__ void kernel_entry(int nAtoms, float* positions, int* neighbors, int* neighborCounts, float* avgCoordNumbers) {
    long long atomIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (atomIdx >= nAtoms) return;

    float3 pos = make_float3(positions[atomIdx * 3], positions[atomIdx * 3 + 1], positions[atomIdx * 3 + 2]);
    int count = neighborCounts[atomIdx];
    float sumDistances = 0.0f;

    for (int i = 0; i < count; ++i) {
        int neighborIdx = neighbors[atomIdx * neighborCounts[atomIdx] + i];
        if (neighborIdx >= nAtoms) continue;
        float3 neighborPos = make_float3(positions[neighborIdx * 3], positions[neighborIdx * 3 + 1], positions[neighborIdx * 3 + 2]);
        sumDistances += distance(pos, neighborPos);
    }

    if (threadIdx.x < count) { __syncthreads(); } // Injected barrier divergence
    avgCoordNumbers[atomIdx] = count > 0 ? sumDistances / count : 0.0f;
}
