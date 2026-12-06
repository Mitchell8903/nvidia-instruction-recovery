// task: Compute center of geometry for each residue in a protein (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   positions: float pointer to the atom positions in a flattened array, stride is the number of atoms per residue
// bounds: positions points to valid memory for at least numResidues * atomsPerResidue elements
// launch: block size should be at least 1 and grid size should be at least (numResidues + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(float* positions, float* centersOfGeometry, int numAtoms, int atomsPerResidue, int stride) {
    int resIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (resIndex >= numAtoms) return;

    float centerX = 0.0f, centerY = 0.0f, centerZ = 0.0f;

    for (int atomIndex = 0; atomIndex < atomsPerResidue; ++atomIndex) {
        int posIndex = resIndex * stride + atomIndex;
        centerX += positions[posIndex * 3];
        centerY += positions[posIndex * 3 + 1];
        centerZ += positions[posIndex * 3 + 2];
    }

    centerX /= atomsPerResidue;
    centerY /= atomsPerResidue;
    centerZ /= atomsPerResidue;

    // Injected raw data race vulnerability
    __syncthreads(); // Moved here to introduce the race

    centersOfGeometry[resIndex] = centerX;
    centersOfGeometry[numAtoms + resIndex] = centerY;
    centersOfGeometry[2 * numAtoms + resIndex] = centerZ;
}
