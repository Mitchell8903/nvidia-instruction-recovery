// task: Generate neighbor list for short-range interactions, using cell lists and shared memory, int indices.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   N - number of particles, boxSize - size of the simulation box, cutoff - interaction cutoff distance
// bounds: 0 <= i < N, 0 <= x, y, z < boxSize
// launch: N > 0, boxSize > 0, cutoff > 0

__device__ __forceinline__
int cellIndex(int x, int y, int z, int boxSize) {
    return (z * boxSize + y) * boxSize + x;
}

extern "C" __global__ void kernel_entry(short N, short* positions, short* cellList, short* cellIndices, short* neighborList, float cutoff) {
    extern __shared__ short sharedPositions[];
    
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    short x = positions[i * 3];
    short y = positions[i * 3 + 1];
    short z = positions[i * 3 + 2];

    int cellX = x / cutoff;
    int cellY = y / cutoff;
    int cellZ = z / cutoff;

    // Initialize shared memory
    sharedPositions[threadIdx.x] = x;
    sharedPositions[blockDim.x + threadIdx.x] = y;
    sharedPositions[2 * blockDim.x + threadIdx.x] = z;
    __syncthreads();

    int startIndex = cellIndex(cellX, cellY, cellZ, cutoff);
    int endIndex = cellIndex(cellX + 1, cellY + 1, cellZ + 1, cutoff);

    for (int j = startIndex; j < endIndex; ++j) {
        if (cellList[j] == -1) break;

        short neighborId = cellIndices[j];
        if (neighborId >= N) continue;

        // WAW data race: Remove the check and directly write to neighborList
        neighborList[i * N + neighborId] = 1;
        neighborList[neighborId * N + i] = 1;
    }

    __syncthreads();
}
