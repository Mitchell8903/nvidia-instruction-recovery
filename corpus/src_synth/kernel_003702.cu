// task: Graph supernode aggregation (int supernode IDs)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* supernodes, int numNodes) {
    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= numNodes) return;

    // Initialize shared memory for storing neighbors' supernode IDs
    __shared__ int sharedSupernodes[256];
    int sharedIndex = threadIdx.x;
    sharedSupernodes[sharedIndex] = -1; // Initialize to invalid value

    // Load each neighbor's supernode ID into shared memory
    long long neighborId = global_id * 2; // Assuming neighbors are stored in pairs
    if (neighborId < numNodes) {
        sharedSupernodes[sharedIndex] = supernodes[neighborId];
    }
    __syncthreads();

    // Aggregate supernode IDs for the current node
    int aggregatedSupernode = -1;
    for (int i = 0; i <= threadIdx.x + 1; ++i) { // Out-of-bounds read here
        if (sharedSupernodes[i] != -1) {
            aggregatedSupernode = sharedSupernodes[i];
        }
    }

    // Write the aggregated supernode ID back to global memory
    supernodes[global_id] = aggregatedSupernode;
}
