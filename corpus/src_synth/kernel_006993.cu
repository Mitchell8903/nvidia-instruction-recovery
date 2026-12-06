// task: Copy particle positions from global to shared memory with padding (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pos: pointer to input particle positions
// bounds: gridDim.x * blockDim.x must be >= number of particles
// launch: 1D block, 1D grid

__device__ void copy_with_padding(const float* pos, float* shared_pos, int num_particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_particles) {
        shared_pos[threadIdx.x] = pos[idx]; // Removed the atomicAdd and replaced with a plain write
    } else {
        shared_pos[threadIdx.x] = 0.0f; // padding value
    }
    __syncthreads();
}

extern "C" __global__ void kernel_entry(const float* pos, float* shared_pos, int num_particles) {
    copy_with_padding(pos, shared_pos, num_particles);
}
