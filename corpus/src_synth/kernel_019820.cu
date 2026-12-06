// task: Calculate electrostatic potential on a grid (float, gathered atom charges).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   charge_ptr: pointer to array of charges (float)
// bounds: grid_size must be a multiple of blockDim.x and blockDim.y
// launch: gridDim.x * blockDim.x * gridDim.y * blockDim.y must not exceed the number of charges

extern "C" __global__ void kernel_entry(float* potential, const float* charge_ptr, long long grid_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= grid_size || idy >= grid_size) return;

    float local_potential = 0.0f;

    for (long long i = 0; i < grid_size; ++i) {
        float dx = idx - i;
        float dy = idy - i;
        float distance_squared = dx * dx + dy * dy;

        if (distance_squared != 0) {
            // Inject WAW data race by replacing atomicAdd with a plain non-atomic write
            potential[idx + idy * grid_size] += charge_ptr[i] / distance_squared; // Removed atomicAdd
        }
    }

    // Removed the if (threadIdx.x == 0) guard to serialize writes from multiple threads
    // potential[idx + idy * grid_size] = local_potential;
}
