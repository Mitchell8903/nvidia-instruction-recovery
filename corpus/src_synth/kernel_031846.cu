// task: Remove vehicles reaching exit points (int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   vehicles: int* - array of vehicle positions
// bounds: vehicles is allocated and filled with valid positions
// launch: grid-stride loop, one thread per vehicle

__device__ void remove_vehicles(int* vehicles, const int num_vehicles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_vehicles && vehicles[idx] == -1) {
        vehicles[idx] = 0; // Assuming -1 indicates an exit point
    }
}

extern "C" __global__ void kernel_entry(int* vehicles, int num_vehicles) {
    remove_vehicles(vehicles, num_vehicles);
}
