// task: Perform a kinetic energy repartitioning for a system (float, scaling velocities)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   vel: input velocity array [N], mass: input mass array [N], new_vel: output velocity array [N]
// bounds: N > 0, vel and mass are valid pointers
// launch: threads per block = 256

extern "C" __global__ void kernel_entry(float* vel, float* mass, float* new_vel, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        // Remove the synchronization barrier here
        float mass_inv = 1.0f / mass[idx];
        __syncthreads(); // Move this barrier before the read phase to introduce the race
        new_vel[idx] = vel[idx] * mass_inv; // This read races with the above write
    }
}
