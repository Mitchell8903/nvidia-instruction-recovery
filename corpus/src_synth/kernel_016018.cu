// task: Update sea surface height using tidal forcing (float).
// injection_type: safe

// args:   float* heights - pointer to sea surface heights
// bounds: 0 <= i < width * height; 0 <= time_index < num_times
// launch: grid-stride loop; varying launch configs allowed

#include <cuda_runtime.h>

__device__ void update_sea_height(float& h, float tidal_force) {
    h += tidal_force;
}

extern "C" __global__ void kernel_entry(float* heights, float* tidal_forces, int width, int height, int num_times) {
    int global_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_index >= width * height) return;

    for (int time_index = 0; time_index < num_times; ++time_index) {
        float* heights_ptr = heights + global_index;
        float* tidal_forces_ptr = tidal_forces + global_index * num_times + time_index;

        __syncthreads(); // Ensure all threads are ready to access the shared memory
        update_sea_height(*heights_ptr, *tidal_forces_ptr);
    }
}
