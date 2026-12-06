// task: Compute center of mass for all labeled regions in a single pass (atomic accumulation)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: input array with labeled regions, labels: array to store center of masses, weights: weights of each region
// bounds: data is 2D grid, labels and weights are 1D arrays, sizes are (gridX * gridY), gridX * gridY, gridX * gridY respectively
// launch: 1 block with blockDim.x = gridX, blockDim.y = gridY

extern "C" __global__ void kernel_entry(float* data, float* labels, float* weights, int gridX, int gridY) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < gridX && y <= gridY) { // Modified to introduce out-of-bounds read
        long long idx = y * gridX + x;
        float value = data[idx];
        int label = labels[idx];

        // Atomic update for center of mass and weight
        atomicAdd(&labels[label], value);
        atomicAdd(&weights[label], 1.0f);
    }
}
