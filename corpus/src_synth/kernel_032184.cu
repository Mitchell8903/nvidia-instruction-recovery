// task: Compute inventory carrying cost for period (float, sum reduction, in-place).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* inventory - input inventory values, float* costs - output costs, int* counts - item counts, int itemCount - number of items
// bounds: itemCount > 0
// launch: grid-stride loop, each thread processes one item
extern "C" __global__ void kernel_entry(float* inventory, float* costs, int* counts, int itemCount) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= itemCount) return;

    // Initialize shared memory for the cost calculation
    extern __shared__ float sharedCosts[];
    float localCost = 0.0f;

    // Perform in-place cost computation using grid-stride loop
    for (int i = tid; i < itemCount; i += blockDim.x * gridDim.x) {
        if (i < itemCount) {
            localCost += inventory[i] * counts[i];
        }
    }

    // Sum up the costs within each block
    __syncthreads();
    int s = blockDim.x / 2;
    while (s > 0) {
        if (tid < s) {
            sharedCosts[tid] += sharedCosts[tid + s];
        }
        __syncthreads();
        s >>= 1;
    }

    // Write the result to global memory
    costs[blockIdx.x] = sharedCosts[0];  // Race condition here: multiple threads can write to the same index in costs without coordination
}
