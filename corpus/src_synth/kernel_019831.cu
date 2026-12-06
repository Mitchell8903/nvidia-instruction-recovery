// task: Filter neighbor list for specific atom types (int, out-of-place).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int* neighborList,   // [nAtoms * maxNeighbors]: input neighbor list
    const int* atomTypes,      // [nAtoms]: atom types of each atom
    int* outputNeighborList,  // [nAtoms * maxNeighbors]: output filtered neighbor list
    const int* outTypes,        // [nAtoms]: target atom types to filter for
    int nAtoms,                // number of atoms
    int maxNeighbors           // maximum number of neighbors per atom
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(nAtoms * maxNeighbors)) return;

    int atomType = atomTypes[idx / maxNeighbors];
    int neighbor = neighborList[idx];  // Original line

    if (atomType == outTypes[neighbor / maxNeighbors]) {
        outputNeighborList[idx] = neighbor;
    } else {
        outputNeighborList[idx] = -1; // or some invalid value
    }
}
