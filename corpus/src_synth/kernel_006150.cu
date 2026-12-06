// task: Update velocities in a particle system with drag force (float, in-place, `v_new = v_old * (1 - dt * drag_coeff)`)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   v_old: input velocity array
// bounds: v_old is a 1D array with size at least num_particles
// launch: grid-stride loop over particles, block size can be any positive integer

__device__ float drag_force(float v, float dt, float drag_coeff) {
    return v * (1 - dt * drag_coeff);
}

extern "C" __global__ void kernel_entry(float* v_old, float dt, float drag_coeff, int num_particles) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_particles && threadIdx.x % 2 == 0) { // Divergent condition
        v_old[idx] = drag_force(v_old[idx], dt, drag_coeff);
    }
    __syncthreads(); // Barrier inside the divergent if block
}
