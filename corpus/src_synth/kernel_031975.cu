// task: Identify vehicles that are switching roads at an intersection (int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   road_ids: array of road IDs for each vehicle
// bounds: gridDim.x * blockDim.x must equal the number of vehicles
// launch: one block per vehicle
extern "C" __global__ void kernel_entry(const int* road_ids, int* intersections) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    const int current_road = road_ids[idx];
    // Removed the first __syncthreads()

    if (intersections[current_road] == 0) {
        intersections[current_road] = 1;
    } else {
        intersections[current_road] = 2; // vehicle switching roads
    }

    // Moved the second __syncthreads() to before the write instead of after it
}
