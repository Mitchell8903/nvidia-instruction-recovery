// task: Simulate a scenario with dynamic changes in road network topology (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   int* roads: pointer to road network topology, int size: number of roads
// bounds: size > 0, roads pointer valid for at least size elements
// launch: grid stride loop over roads

__device__ void updateRoad(int& road) {
    // Example operation: increment each road by 1 (VULNERABILITY INJECTION)
    road = 42; // Removed atomicAdd and serialisation guard
}

extern "C" __global__ void kernel_entry(int* roads, int size) {
    if (blockIdx.x * blockDim.x + threadIdx.x < size) {
        long long idx = blockIdx.x * blockDim.x + threadIdx.x;
        updateRoad(roads[idx]);
    }
}
