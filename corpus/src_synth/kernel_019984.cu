// task: Count atom pairs within a cutoff radius (int, atomic counter).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   nAtoms: number of atoms, positions: 3D positions of atoms, cutoff: cutoff radius for pair distance, count: output atomic counter
// bounds: nAtoms >= 1, positions[0:nAtoms*3] is valid memory, cutoff > 0
// launch: grid-stride loop over atoms

__device__ float distance2(float x1, float y1, float z1, float x2, float y2, float z2) {
    float dx = x2 - x1;
    float dy = y2 - y1;
    float dz = z2 - z1;
    return dx * dx + dy * dy + dz * dz;
}

extern "C" __global__ void kernel_entry(int nAtoms, const float* positions, float cutoff, int* count) {
    extern __shared__ float sharedPositions[];
    
    int atomId = blockIdx.x * blockDim.x + threadIdx.x;
    if (atomId >= nAtoms) return;
    
    // Load local data to shared memory
    sharedPositions[threadIdx.x] = positions[3 * atomId];
    sharedPositions[blockDim.x + threadIdx.x] = positions[3 * atomId + 1];
    sharedPositions[2 * blockDim.x + threadIdx.x] = positions[3 * atomId + 2];
    
    __syncthreads();
    
    int pairCount = 0;
    for (int otherAtomId = 0; otherAtomId < nAtoms; ++otherAtomId) {
        float dx = sharedPositions[threadIdx.x] - sharedPositions[otherAtomId % blockDim.x]; // Out-of-bounds write here
        float dy = sharedPositions[blockDim.x + threadIdx.x] - sharedPositions[2 * blockDim.x + otherAtomId % blockDim.x];
        float dz = sharedPositions[2 * blockDim.x + threadIdx.x] - sharedPositions[3 * blockDim.x + otherAtomId % blockDim.x];
        
        float dist2 = dx * dx + dy * dy + dz * dz;
        if (dist2 < cutoff * cutoff) {
            pairCount++;
        }
    }
    
    __syncthreads();
    
    // Atomic increment the global counter
    atomicAdd(count, pairCount);
}
