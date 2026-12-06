// task: Update road segment properties like number of lanes (int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   roads: pointer to road segment data, num_roads: number of road segments
// bounds: num_roads > 0
// launch: grid-stride loop with dynamic shared memory

extern "C" __global__ void kernel_entry(int* roads, int num_roads) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_roads) {
        // Example operation: increment the number of lanes by 1
        roads[idx] += 1;
    }
}
