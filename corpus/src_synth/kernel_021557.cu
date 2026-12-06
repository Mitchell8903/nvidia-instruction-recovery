// task: Batched update of float worker positions for multiple construction projects
// injection_type: oob_read

// args:   pos (float pointer to worker positions), vel (float pointer to velocities), dt (float time step)
// bounds: pos and vel must be valid pointers with the same length
// launch: grid size is the number of workers, block size can vary

extern "C" __global__ void kernel_entry(float* pos, float* vel, float dt) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Update position
    pos[idx] += vel[idx + 1] * dt; // Out-of-bounds read: access a[tid + offset + 1]
}
