// task: Query a cell-based spatial hash map for neighbors of a point (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float3 position - center point to query
// bounds: bounds are assumed to be multiples of the cell size
// launch: grid and block sizes should match or block size should fit within the grid dimensions

extern "C" __global__ void kernel_entry(float3* positions, float* results, int numPoints, float radius) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPoints) return;

    float3 center = positions[idx];
    int cellSizeInv = 1.0f / radius; // Assuming radius is the size of a cell

    int x = static_cast<int>(center.x * cellSizeInv);
    int y = static_cast<int>(center.y * cellSizeInv);
    int z = static_cast<int>(center.z * cellSizeInv);

    int startX = max(x - 1, 0);
    int startY = max(y - 1, 0);
    int startZ = max(z - 1, 0);
    int endX = min(x + 1, numPoints / (cellSizeInv * cellSizeInv * cellSizeInv));
    int endY = min(y + 1, numPoints / (cellSizeInv * cellSizeInv * cellSizeInv));
    int endZ = min(z + 1, numPoints / (cellSizeInv * cellSizeInv * cellSizeInv));

    for (int i = startX; i < endX; ++i) {
        for (int j = startY; j < endY; ++j) {
            for (int k = startZ; k < endZ; ++k) {
                int neighborIdx = i + j * numPoints / (cellSizeInv * cellSizeInv) + k * numPoints;
                if (neighborIdx == idx) continue;

                float3 neighbor = positions[neighborIdx];
                float dist = sqrt((center.x - neighbor.x) * (center.x - neighbor.x) +
                                  (center.y - neighbor.y) * (center.y - neighbor.y) +
                                  (center.z - neighbor.z) * (center.z - neighbor.z));

                if (dist <= radius) {
                    results[idx] = dist;
                }
            }
        }
    }
}
