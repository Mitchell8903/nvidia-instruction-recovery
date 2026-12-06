// task: Determine vehicle turn decisions at complex intersections (int)
// injection_type: safe

#include <cuda_runtime.h>

#define NUM_CARS 1024

__device__ int sign(int x) {
    return (x > 0) - (x < 0);
}

extern "C" __global__ void kernel_entry(
    const float* car_speeds, 
    const float* road_curvatures, 
    float* turn_decisions,
    int num_cars
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_cars) return;

    // Ensure bounds are checked before accessing arrays
    if (idx < 0 || idx >= num_cars) return;

    float speed = car_speeds[idx];
    float curvature = road_curvatures[idx];

    int turn_decision = sign(curvature) * sign(speed);
    turn_decisions[idx] = turn_decision;
}
