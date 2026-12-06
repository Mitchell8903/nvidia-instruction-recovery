// task: Compute RMSD (Root Mean Square Deviation) between two sets of atomic coordinates, float.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* pos1,  // Atomic coordinates for set 1
    const float* pos2,  // Atomic coordinates for set 2
    const int* indices, // Indices of atoms to include in the RMSD calculation
    int numAtoms,       // Number of atoms to consider
    float* rmsd         // Output RMSD value
) {
    __shared__ float sharedSum;
    __syncthreads();

    if (threadIdx.x == 0) {
        sharedSum = 0.0f;
    }
    __syncthreads();

    int atomIndex = blockIdx.x * blockDim.x + threadIdx.x;
    float devSquared = 0.0f;

    while (atomIndex < numAtoms) {
        int index = indices[atomIndex];
        float dx = pos1[index * 3] - pos2[index * 3];
        float dy = pos1[index * 3 + 1] - pos2[index * 3 + 1];
        float dz = pos1[index * 3 + 2] - pos2[index * 3 + 2];
        devSquared += dx * dx + dy * dy + dz * dz;
        atomIndex += blockDim.x * gridDim.x;
    }

    // WAW data race: multiple threads write to the same memory address without coordination
    sharedSum = devSquared; // Plain non-atomic write instead of atomicAdd

    __syncthreads();

    if (threadIdx.x == 0) {
        float rmsdVal = sqrtf(sharedSum / numAtoms);
        *rmsd = rmsdVal;
    }
}
