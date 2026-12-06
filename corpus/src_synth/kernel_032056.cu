// task: Update vehicle states using `double` precision for route calculation (double)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* states, double* routes, int num_vehicles, int num_points) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_vehicles) return;

    for (int i = 0; i <= num_points - 1; ++i) { // Out-of-bounds read here
        double dx = routes[idx * num_points + i + 1] - routes[idx * num_points + i];
        double dy = routes[idx * num_points + i + 2] - routes[idx * num_points + i + 1];
        double dist = sqrt(dx * dx + dy * dy);
        states[idx * num_points + i] += dist;
    }
}
