// task: Generate a list of atom pairs within a cutoff distance, int indices.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   nAtoms: number of atoms, positions: (x, y, z) coordinates for each atom as float arrays, cutoff: cutoff distance as float, pairs: output array to store atom index pairs as int2 arrays
// bounds: nAtoms > 0, positions is a pointer to an array of floats with at least 3*nAtoms elements, pairs is a pointer to an array of int2s with enough space for all pairs
// launch: grid-stride loop over atoms

__device__ __forceinline__ float distance(float x1, float y1, float z1, float x2, float y2, float z2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
}

extern "C" __global__ void kernel_entry(int nAtoms, const float* positions, float cutoff, int2* pairs) {
    long long atomIdx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (atomIdx >= nAtoms) {
        return;
    }

    long long offset = atomIdx * 3;

    for (long long otherAtomIdx = atomIdx; otherAtomIdx < nAtoms; ++otherAtomIdx) { // Shift the read index by +1
        long long otherOffset = otherAtomIdx * 3;
        
        float dx = positions[offset] - positions[otherOffset];
        float dy = positions[offset + 1] - positions[otherOffset + 1];
        float dz = positions[offset + 2] - positions[otherOffset + 2];

        float distSquared = dx * dx + dy * dy + dz * dz;

        if (distSquared <= cutoff * cutoff) {
            pairs[atomIdx * nAtoms + otherAtomIdx].x = atomIdx;
            pairs[atomIdx * nAtoms + otherAtomIdx].y = otherAtomIdx;
        }
    }

    __syncthreads();
}
