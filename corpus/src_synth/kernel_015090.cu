// task: Cluster hits using a region growing algorithm (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   hits[] - input array of hit coordinates (x, y, z)
// bounds: hits[] is at least of size gridSize * blockDim.x * blockDim.y
// launch: gridSize * blockDim.x * blockDim.y must be >= number of hits

extern "C" __global__ void kernel_entry(float* hits) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    if (idx < hits[0]) {
        float x = hits[idx * 3 + 1];
        float y = hits[idx * 3 + 2];
        float z = hits[idx * 3 + 3];

        // region growing logic here
        // Example: find nearby hits within a distance threshold

        // Remove __syncthreads() to introduce WAR data race
    }
}
