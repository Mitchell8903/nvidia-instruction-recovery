// task: Apply a fixed boundary condition to a simulation box (float, reset positions)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data - input/output float array representing simulation box positions
// bounds: data is a 1D array of floats with length N
// launch: gridDim.x * blockDim.x >= N

__device__ void apply_boundary_condition(float* data, int idx) {
    // Example boundary condition: wrap around the simulation box
    const float box_size = 10.0f;
    if (data[idx] < -box_size / 2.0f) {
        data[idx] += box_size; // Removed atomicAdd
    } else if (data[idx] > box_size / 2.0f) {
        data[idx] -= box_size; // Removed atomicAdd
    }
}

extern "C" __global__ void kernel_entry(float* data, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        apply_boundary_condition(data, idx);
    }
}
