// task: Compute virial tensor components from pairwise forces (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   force: [nAtoms * nAtoms] - pairwise force matrix in float
// bounds: nAtoms is a positive integer
// launch: grid stride loop, block size 128

extern "C" __global__ void kernel_entry(float* force, int nAtoms) {
    const int atomIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (atomIndex >= nAtoms) return;

    float virial[6] = {0.0f}; // Initialize virial tensor components

    for (int i = 0; i < nAtoms; ++i) {
        const int forceOffset = atomIndex * nAtoms + i;
        const float fX = force[forceOffset];
        const float fY = force[forceOffset + nAtoms];
        const float fZ = force[forceOffset + 2 * nAtoms];

        virial[0] += fX; // xx
        virial[1] += fY; // yy
        virial[2] += fZ; // zz
        virial[3] += fX * i; // xy
        virial[4] += fY * i; // yz
        virial[5] += fZ * i; // zx
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        atomicAdd(&force[nAtoms * nAtoms], virial[0]);
        atomicAdd(&force[nAtoms * nAtoms + 1], virial[1]);
        atomicAdd(&force[nAtoms * nAtoms + 2], virial[2]);
        atomicAdd(&force[nAtoms * nAtoms + 3], virial[3]);
        atomicAdd(&force[nAtoms * nAtoms + 4], virial[4]);
        atomicAdd(&force[nAtoms * nAtoms + 5], virial[5]);
    }
}
