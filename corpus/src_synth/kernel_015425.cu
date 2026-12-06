// task: Calculate `double` velocity dispersion anisotropy parameter.
// injection_type: waw_data_race

// args:   double* disp_out, const double* velocities, int n_particles
// bounds: n_particles > 0
// launch: grid stride loop

extern "C" __global__ void kernel_entry(double* disp_out, const double* velocities, int n_particles) {
    extern __shared__ double shared_mem[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_particles) return;

    double x2 = 0.0, y2 = 0.0, z2 = 0.0;

    // Shared memory for velocities
    shared_mem[threadIdx.x] = velocities[idx];
    __syncthreads();

    // Calculate squared velocity components
    if (threadIdx.x < n_particles) {
        double v = shared_mem[threadIdx.x];
        x2 += v * v;
    }
    __syncthreads();

    // Reduce to one thread
    disp_out[blockIdx.x] = x2 / n_particles;  // Removed conditional check
}
