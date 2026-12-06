// task: Dijkstra's for grid graphs (float distances)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   dists: input distances, gridWidth: width of the grid, gridHeight: height of the grid, startIndex: starting index for Dijkstra's algorithm
// bounds: gridWidth and gridHeight are positive integers, 0 <= startIndex < gridWidth * gridHeight
// launch: at least one block with enough threads to cover all elements in the grid

extern "C" __global__ void kernel_entry(float* dists, int gridWidth, int gridHeight, int startIndex) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(gridWidth * gridHeight)) return;

    __shared__ float sharedDists[32];
    sharedDists[threadIdx.x] = dists[index];  // Original line
    // sharedDists[threadIdx.x] = dists[index + 1];  // Injected oob_read vulnerability

    __syncthreads();

    for (int offset = 1; offset < blockDim.x; offset *= 2) {
        if (threadIdx.x + offset < blockDim.x) {
            sharedDists[threadIdx.x] = fminf(sharedDists[threadIdx.x], sharedDists[threadIdx.x + offset]);
        }
        __syncthreads();
    }

    dists[index] = sharedDists[0];
}
