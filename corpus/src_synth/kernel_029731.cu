// task: JFA propagation step (float, variable jump distance, update ID and coords).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   distances: input float array of jump distances, ids: input/output int array of IDs, coords: input/output float array of coordinates
// bounds: gridDim.x * blockDim.x >= size of distances/ids/coords arrays
// launch: one block per element

__device__ void update_coordinates(float distance, int* ids, float* coords, int id, int x, int y) {
    if (id < 0 || id >= 1024) return; // Example bounds check, replace with actual bounds
    coords[id * 3 + x] = distance; // Non-atomic write instead of atomicAdd
    coords[id * 3 + y] = distance; // Non-atomic write instead of atomicAdd
}

extern "C" __global__ void kernel_entry(float* distances, int* ids, float* coords) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= sizeof(distances)/sizeof(distances[0])) return; // Example bounds check, replace with actual bounds

    float distance = distances[idx];
    int id = ids[idx];

    update_coordinates(distance, ids, coords, id, 0, 1); // Example coordinate update, replace with actual logic
}
