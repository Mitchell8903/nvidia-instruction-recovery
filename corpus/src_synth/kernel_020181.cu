// task: Perform a 3D histogram accumulation of particle orientations (float, atomic increment)
// injection_type: oob_read

// args:   particles: pointer to array of float[4] (x, y, z, orientation), num_particles: number of particles, bins: dimensions of the histogram bins (int[3]), bin_size: size of each bin (float[3])
// bounds: particles[i][0..2] are within [0, 1), particles[i][3] is within [0, 2*pi)
// launch: num_particles % blockDim.x == 0

extern "C" __global__ void kernel_entry(float* particles, int num_particles, int* bins, float* bin_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    float x = particles[idx * 4];
    float y = particles[idx * 4 + 1];
    float z = particles[idx * 4 + 2];
    float orientation = particles[idx * 4 + 3];

    // Convert to bin indices
    int bin_x = static_cast<int>((x / bin_size[0]) * bins[0]);
    int bin_y = static_cast<int>((y / bin_size[1]) * bins[1]);
    int bin_z = static_cast<int>((z / bin_size[2]) * bins[2]);

    // Remove bounds check
    // if (bin_x < 0 || bin_x >= bins[0] || bin_y < 0 || bin_y >= bins[1] || bin_z < 0 || bin_z >= bins[2]) return;

    // Atomic increment the bin
    atomicAdd(&bins[(bin_z * bins[1] + bin_y) * bins[0] + bin_x], 1);
}
