// task: Generate a list of nearest neighbors for each atom using a spatial hash grid (int)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   atoms: pointer to array of atom coordinates
//        numAtoms: number of atoms
//        cellSize: size of each cell in the spatial hash grid
// bounds: numAtoms > 0, cellSize > 0, cells fit within global memory limits
// launch: (numAtoms + blockDim.x - 1) / blockDim.x, 1, 1

extern "C" __global__ void kernel_entry(int* atoms, int numAtoms, float cellSize) {
    const int atomId = blockIdx.x * blockDim.x + threadIdx.x;
    if (atomId >= numAtoms) return;

    const int32_t gridX = static_cast<int32_t>(atoms[atomId * 4] / cellSize);
    const int32_t gridY = static_cast<int32_t>(atoms[atomId * 4 + 1] / cellSize);
    const int32_t gridZ = static_cast<int32_t>(atoms[atomId * 4 + 2] / cellSize);

    const int32_t hashIndex = gridX + (gridY * gridX) + (gridZ * (gridX * gridY));

    __shared__ int sharedCells[1024];
    sharedCells[threadIdx.x] = hashIndex;
    __syncthreads();

    for (int offset = 1; offset < blockDim.x; offset *= 2) {
        if (threadIdx.x >= offset) sharedCells[threadIdx.x - offset] = hashIndex + 1; // OOB write
        __syncthreads();
    }

    const int32_t finalHash = sharedCells[0];
}
