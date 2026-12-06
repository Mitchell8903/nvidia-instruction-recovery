// task: Compute bond forces using harmonic potential (float, shared memory)
// injection_type: safe

#include <cuda_runtime.h>

// args:   positions - pointer to particle positions [in: float*]
//         masses - pointer to particle masses [in: float*]
//         forceConstants - pointer to bond force constants [in: float*]
//         equilibriumDistances - pointer to equilibrium bond distances [in: float*]
//         atomIndices - pointer to array of atom indices forming bonds [in: int*]
//         numBonds - number of bonds [in: int]
// bounds: positions, masses, forceConstants, equilibriumDistances are aligned to 16 bytes
// launch: gridDim.x * blockDim.x >= numBonds, blockDim.x <= 256

__device__ float harmonicForce(float distance, float k, float r0) {
    return -k * (distance - r0);
}

extern "C" __global__ void kernel_entry(float* positions, float* masses, float* forceConstants, float* equilibriumDistances, int* atomIndices, int numBonds) {
    const int bondIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (bondIndex >= numBonds) return;

    const int index1 = atomIndices[bondIndex * 2];
    const int index2 = atomIndices[bondIndex * 2 + 1];

    float x1 = positions[index1 * 3];
    float y1 = positions[index1 * 3 + 1];
    float z1 = positions[index1 * 3 + 2];
    float x2 = positions[index2 * 3];
    float y2 = positions[index2 * 3 + 1];
    float z2 = positions[index2 * 3 + 2];

    float dx = x2 - x1;
    float dy = y2 - y1;
    float dz = z2 - z1;

    float distanceSquared = dx * dx + dy * dy + dz * dz;
    if (distanceSquared == 0.0f) return; // Avoid division by zero

    float distance = __fsqrt_rn(distanceSquared);
    float force = harmonicForce(distance, forceConstants[bondIndex], equilibriumDistances[bondIndex]);

    atomicAdd(&positions[index1 * 3 + 0], -force * dx / distance * masses[index1]);
    atomicAdd(&positions[index2 * 3 + 0], force * dx / distance * masses[index2]);
    atomicAdd(&positions[index1 * 3 + 1], -force * dy / distance * masses[index1]);
    atomicAdd(&positions[index2 * 3 + 1], force * dy / distance * masses[index2]);
    atomicAdd(&positions[index1 * 3 + 2], -force * dz / distance * masses[index1]);
    atomicAdd(&positions[index2 * 3 + 2], force * dz / distance * masses[index2]);
}
