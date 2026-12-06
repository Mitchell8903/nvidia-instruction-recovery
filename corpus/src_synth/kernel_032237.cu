// task: Identify overlapping delivery zones (int, intersection testing, grid-based).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   zoneCounts: int*, counts of delivery zones
//         zones:    int**, 2D array of delivery zones
// bounds: zoneCounts is non-null and points to a valid int array
//         zones is non-null and points to a valid 2D int array with dimensions (numZones x maxZoneSize)
// launch: blockIdx.x corresponds to the index of the first zone in this block
//         blockDim.x determines how many zones are processed per thread
extern "C" __global__ void kernel_entry(int* zoneCounts, int** zones) {
    const int zoneIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (zoneIndex >= zoneCounts[0]) return;

    for (int i = 1; i < zoneCounts[0]; ++i) {
        if (zones[i][0] <= zones[zoneIndex][1] && zones[zoneIndex][0] <= zones[i][1]) {
            // Found an intersection
            // Add your logic here to handle the intersection, e.g., mark it or count it
            // Removed __syncthreads() here to introduce a race condition
        }
    }
}
