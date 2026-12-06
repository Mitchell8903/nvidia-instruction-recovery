// task: Simulate drone battery life on routes (float, energy consumption model).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   route_points: input float array of drone flight points
//         num_points: number of points in the route
//         energy_consumption_model: function pointer to a per-point energy consumption model
// bounds: route_points is at least num_points long
// launch: grid stride loop, num_points <= 1024
extern "C" __global__ void kernel_entry(float* route_points, int num_points, float (*energy_consumption_model)(float)) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    float point = route_points[idx];
    float energy_consumed = energy_consumption_model(point);
    route_points[idx + 1] = energy_consumed; // simulate updating battery life
}
