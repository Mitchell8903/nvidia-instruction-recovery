// task: Accumulate density matrix gradient contributions for analytic forces, float.
// injection_type: safe

#include <cuda_runtime.h>

// args:   nAtoms (int): number of atoms,
//         atomX (float*): x-coordinates of atoms,
//         atomY (float*): y-coordinates of atoms,
//         atomZ (float*): z-coordinates of atoms,
//         forceX (float*): x-component of forces on atoms,
//         forceY (float*): y-component of forces on atoms,
//         forceZ (float*): z-component of forces on atoms,
//         densityMatrix (float*): shared memory for density matrix gradient contributions
// bounds: nAtoms > 0, atomX/Y/Z, forceX/Y/Z are properly allocated and accessible.
// launch: Grid-stride loop over all atoms.

__device__ float calculateForce(int i, int j, float x1, float y1, float z1, float x2, float y2, float z2) {
    float dx = x2 - x1;
    float dy = y2 - y1;
    float dz = z2 - z1;
    float rSquared = dx * dx + dy * dy + dz * dz;
    if (rSquared == 0.0f) return 0.0f; // Avoid division by zero
    float invRSquared = 1.0f / rSquared;
    float force = -48.0f * invRSquared * (invRSquared * invRSquared - 1.0f);
    return dx * force, dy * force, dz * force;
}

extern "C" __global__ void kernel_entry(int nAtoms, const float* atomX, const float* atomY, const float* atomZ, const float* forceX, const float* forceY, const float* forceZ, float* densityMatrix) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nAtoms) return;

    float x1 = atomX[i];
    float y1 = atomY[i];
    float z1 = atomZ[i];

    for (int j = 0; j < nAtoms; ++j) {
        int offset = j * 3 + i;
        if (i != j) {
            densityMatrix[offset] += calculateForce(i, j, x1, y1, z1, atomX[j], atomY[j], atomZ[j]);
        }
    }

    __syncthreads();
}
