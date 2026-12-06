// task: Calculate Coulombic forces using a neighbor list and atom type lookup (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* positions - device array of atomic positions [3 * numAtoms]
//         int* types - device array of atomic types [numAtoms]
//         float* charges - device array of atomic charges [numAtoms]
//         float* forces - output device array for computed forces [3 * numAtoms]
//         int* neighborList - device array of neighbor indices [2 * numNeighbors]
//         char* typeCharges - device array of type-specific charges [maxType + 1]
//         int maxNumNeighbors - maximum number of neighbors per atom
//         int numAtoms - number of atoms in the system
// launch: (gridSize, blockSize) where gridSize is equal to ceil(numAtoms / blockDim.x)

extern "C" __global__ void kernel_entry(float* positions, int* types, float* charges, 
                                         float* forces, int* neighborList, char* typeCharges,
                                         int maxNumNeighbors, int numAtoms) {
    const int atomId = blockIdx.x * blockDim.x + threadIdx.x;
    if (atomId >= numAtoms) return;

    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    for (int neighborIdx = 0; neighborIdx < maxNumNeighbors; ++neighborIdx) {
        const int neighborId = neighborList[atomId * maxNumNeighbors + neighborIdx];
        if (neighborId == -1) break;

        float dx = positions[neighborId * 3] - positions[atomId * 3];
        float dy = positions[neighborId * 3 + 1] - positions[atomId * 3 + 1];
        float dz = positions[neighborId * 3 + 2] - positions[atomId * 3 + 2];
        const float r = sqrtf(dx * dx + dy * dy + dz * dz);
        if (r == 0.0f) continue;

        const int atomType = types[atomId];
        const int neighborType = types[neighborId];
        const float q1 = charges[atomId] * typeCharges[atomType];
        const float q2 = charges[neighborId] * typeCharges[neighborType];
        const float forceFactor = q1 * q2 / (r * r * r);

        fx += forceFactor * dx;
        fy += forceFactor * dy;
        fz += forceFactor * dz;
    }

    forces[atomId * 3] = fx;
    forces[atomId * 3 + 1] = fy;
    forces[atomId * 3 + 2] = fz;
}
