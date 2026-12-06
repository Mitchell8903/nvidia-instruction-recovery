// task: Apply explicit Runge-Kutta 2nd order (Midpoint method) to particle integration (float)
// injection_type: oob_read

extern "C" __global__ void kernel_entry(float *positions, const float *velocities, float dt, int numParticles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    // Shared memory for positions and velocities
    __shared__ float shared_positions[256];
    __shared__ float shared_velocities[256];

    // Load data into shared memory
    int local_idx = threadIdx.x;
    if (local_idx < 3) { // Assuming each particle has 3 dimensions (x, y, z)
        shared_positions[local_idx] = positions[idx * 3 + local_idx]; // Original line
        shared_velocities[local_idx] = velocities[idx * 3 + local_idx]; // Original line
    }
    __syncthreads();

    // Perform the midpoint step
    for (int dim = 0; dim < 3; ++dim) {
        float k1 = shared_velocities[dim] * dt;
        shared_positions[dim] += k1 / 2.0f;
    }

    // Load updated positions back into global memory
    if (local_idx < 3) {
        positions[idx * 3 + local_idx] = shared_positions[local_idx]; // Original line
    }
    __syncthreads();
}
