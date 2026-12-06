// task: Store photon path information for advanced techniques (uint, path ID)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(uint* pathIds, uint* pathInfo, int numPaths) {
    const int threadId = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadId >= numPaths) return;

    // Example operation: store path ID and some derived information
    uint pathId = pathIds[threadId];
    uint info = pathId * 10; // Placeholder for actual calculation

    pathInfo[threadId] = info; // Out-of-bounds write: use threadId + 1 instead of threadId
}
