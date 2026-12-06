// task: Query a cell-based spatial hash map for neighbors of a 3D point (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pos - query point position (x, y, z)
// bounds: query_point must be within the bounds of the hash map
// launch: dim3(gridSize), dim3(blockSize)
extern "C" __global__ void kernel_entry(float* pos, int* neighbors, int* gridMap, float radius) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1) return; // Only one thread needed for simplicity

    float px = pos[0], py = pos[1], pz = pos[2];
    int gridX = static_cast<int>(px / radius);
    int gridY = static_cast<int>(py / radius);
    int gridZ = static_cast<int>(pz / radius);

    int neighborCount = 0;
    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            for (int z = -1; z <= 1; ++z) {
                int nx = gridX + x, ny = gridY + y, nz = gridZ + z;
                int neighborIndex = gridMap[nx * 64 + ny * 8 + nz];
                while (neighborIndex != -1) {
                    float dx = px - pos[neighborIndex * 3 + 0];
                    float dy = py - pos[neighborIndex * 3 + 1];
                    float dz = pz - pos[neighborIndex * 3 + 2];
                    if (dx * dx + dy * dy + dz * dz < radius * radius) {
                        neighbors[neighborCount++] = neighborIndex;
                    }
                    neighborIndex = neighbors[neighborCount++];
                }
            }
        }
    }

    int tid = threadIdx.x % blockDim.x; // New line
    if (tid < 2) { // Modified condition
        __syncthreads(); // Barrier inside divergent branch
    }

    neighbors[0] = neighborCount; // Store the count of neighbors
}
