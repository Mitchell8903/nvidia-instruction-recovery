// task: VRP with capacity constraints (int8, load representation, shared memory).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   dists: input distance matrix as char
//         loads: input load matrix as int8_t
//         cap:   vehicle capacity as int
// bounds: dists and loads are non-negative, dists is symmetric, load values <= cap
// launch: threads per block = 128, grid size depends on number of customers

__device__ float calculateDistance(int i, int j, const char* dists) {
    return __ldg(&dists[i * 50 + j]); // Assuming max 50 nodes
}

__device__ void updateLoadAndCapacity(int loadIndex, int8_t value, int& currentLoad, int cap) {
    if (loadIndex >= 0 && loadIndex < 50) { // Assuming max 50 nodes
        __shared__ int8_t loads[50];
        loads[threadIdx.x] = __ldg(&value);
        // Removed the barrier here to introduce WAR race
        currentLoad += loads[threadIdx.x];
    }
}

extern "C" __global__ void kernel_entry(const char* dists, const int8_t* loads, int cap) {
    extern __shared__ int sharedMem[];

    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= 50) return; // Assuming max 50 nodes

    int currentLoad = 0;
    for (int otherNode = 0; otherNode < 50; ++otherNode) { // Grid-stride loop
        float distance = calculateDistance(node, otherNode, dists);
        updateLoadAndCapacity(otherNode, loads[otherNode], currentLoad, cap);

        if (currentLoad > cap) break;
    }
}
