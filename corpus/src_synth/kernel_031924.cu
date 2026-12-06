// task: Determine if a vehicle is blocking an intersection (int)
// injection_type: oob_read

// args:   gridDim.x: number of vehicles to check; blockDim.x: 1; sharedMemSize: size of shared memory for vehicle positions and sizes
// bounds: each vehicle's position and size are within valid ranges
// launch: gridDim.x must be positive

#include <cuda_runtime.h>

__device__ bool is_blocking(const int* positions, const int* sizes, int i, int j) {
    if (i == j) return false;
    int xi = positions[i * 2];
    int yi = positions[i * 2 + 1];
    int xi2 = positions[j * 2] + sizes[j * 2]; // OOB READ here
    int yi2 = positions[j * 2 + 1] + sizes[j * 2 + 1];

    return !(xi > xi2 || xi2 < xi) && !(yi > yi2 || yi2 < yi);
}

extern "C" __global__ void kernel_entry(const int* vehicles, const int* num_vehicles, int* blocking_status) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= *num_vehicles) return;

    bool isBlocking = false;
    for (int j = 0; j < *num_vehicles; ++j) {
        isBlocking |= is_blocking(vehicles, vehicles, i, j);
    }

    blocking_status[i] = static_cast<int>(isBlocking);
}
