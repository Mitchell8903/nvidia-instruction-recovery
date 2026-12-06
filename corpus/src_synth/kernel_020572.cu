// task: Compute localized orbital contributions to a property (e.g., Mulliken charges), float.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   nAtoms: number of atoms in the system, floatArray: array of atom properties, cellVolume: volume of the unit cell
// bounds: nAtoms > 0, floatArray is a valid array of size nAtoms * sizeof(float)
// launch: gridDim.x * blockDim.x >= nAtoms

__device__ float computeLocalizedOrbitalContribution(int atomIdx, const float* floatArray) {
    // Example calculation: simple average of atom properties
    return floatArray[atomIdx];
}

extern "C" __global__ void kernel_entry(int nAtoms, const float* floatArray, float* outputArray, float cellVolume) {
    int globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (globalIdx < nAtoms) {
        float contribution = computeLocalizedOrbitalContribution(globalIdx, floatArray);
        // Injected WAW race: atomicAdd replaced with non-atomic write
        outputArray[globalIdx] = contribution; // Removed atomicAdd and replaced with plain store
    }
}
