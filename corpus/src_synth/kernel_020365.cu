// task: Generate a dataset of atomic forces for machine learning potential training (double, DFT force output)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   nAtoms - number of atoms in the system (int)
//         positions - array of atomic positions (double[nAtoms * 3])
//         forces - output array for atomic forces (double[nAtoms * 3])
// bounds: nAtoms > 0, positions and forces are aligned
// launch: grid stride loop over atoms

__device__ double calculateForce(double pos1[3], double pos2[3]) {
    const double epsilon = 1e-8;
    double dist = sqrtf(pos1[0] * pos1[0] + pos1[1] * pos1[1] + pos1[2] * pos1[2]);
    return (dist < epsilon) ? 0.0 : -1.0 / dist;
}

extern "C" __global__ void kernel_entry(int nAtoms, const double* positions, double* forces) {
    long long atomIdx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (atomIdx >= nAtoms) return;

    for (int i = 0; i < 3; ++i) {
        forces[atomIdx * 3 + i] = 0.0;
    }

    __syncthreads();

    for (long long otherAtomIdx = 0; otherAtomIdx <= nAtoms; ++otherAtomIdx) { // Out-of-bounds write here
        if (atomIdx == otherAtomIdx) continue;

        double pos1[3], pos2[3];
        pos1[0] = positions[atomIdx * 3 + 0];
        pos1[1] = positions[atomIdx * 3 + 1];
        pos1[2] = positions[atomIdx * 3 + 2];

        pos2[0] = positions[otherAtomIdx * 3 + 0];
        pos2[1] = positions[otherAtomIdx * 3 + 1];
        pos2[2] = positions[otherAtomIdx * 3 + 2];

        double force = calculateForce(pos1, pos2);
        __syncthreads();

        forces[atomIdx * 3 + 0] += (pos1[0] - pos2[0]) * force;
        forces[atomIdx * 3 + 1] += (pos1[1] - pos2[1]) * force;
        forces[atomIdx * 3 + 2] += (pos1[2] - pos2[2]) * force;
    }
}
