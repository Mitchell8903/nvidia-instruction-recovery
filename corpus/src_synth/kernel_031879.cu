// task: Update pedestrian crossing states at intersections (int)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* intersections, int num_intersections) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_intersections) return;

    // Example operation: toggle pedestrian crossing state at each intersection
    if (intersections[idx] == 0) {
        __syncthreads(); // Missing synchronization barrier
        intersections[idx] = 1;
    } else {
        intersections[idx] = 0;
    }
}
