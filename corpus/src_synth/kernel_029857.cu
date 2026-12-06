// task: Calculate 2nd nearest 3D site ID and distance (float Euclidean).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   siteIDs: array of 3D site IDs, distances: array of distances to reference point, refID: ID of the reference point
// bounds: siteIDs is a 1D array of length N, distances is a 1D array of length N, N > 0
// launch: grid size (N+32-1)/32, block size 32

extern "C" __global__ void kernel_entry(int* siteIDs, float* distances, int refID) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + tid;
    const int N = gridDim.x * blockDim.x;

    // Bounds check
    if (bid >= N) return;

    float minDist = __FLT_MAX__;
    int secondMinSiteID = -1;

    for (int i = 0; i < N; ++i) {
        if (siteIDs[i] == refID) continue;
        const float dist = distances[i];
        if (dist < minDist) {
            // Race condition here
            __threadfence(); // Added fence to ensure previous write is visible before read
            secondMinSiteID = siteIDs[i];
            minDist = dist;
        }
    }

    // Write result to global memory or shared memory as needed
}
