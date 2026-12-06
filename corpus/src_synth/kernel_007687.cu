// task: Compute pressure force with atomic accumulation for thread-safe force updates (float)
// injection_type: safe

// args:   forces[]: output array of pressure forces, positions[]: input array of particle positions, masses[]: input array of particle masses, num_particles: number of particles in the system
// bounds: num_particles is a non-negative integer
// launch: grid size (num_particles + 255) / 256, block size 256

extern "C" __global__ void kernel_entry(float* forces, const float* positions, const float* masses, int num_particles) {
    if (blockIdx.x * blockDim.x + threadIdx.x < num_particles) {
        long long index = blockIdx.x * blockDim.x + threadIdx.x;
        float x = positions[index * 3];
        float y = positions[index * 3 + 1];
        float z = positions[index * 3 + 2];
        float mass = masses[index];

        float force_x = 0.0f, force_y = 0.0f, force_z = 0.0f;

        for (int j = 0; j < num_particles; ++j) {
            if (j != index) {
                long long other_index = j * 3;
                float dx = x - positions[other_index];
                float dy = y - positions[other_index + 1];
                float dz = z - positions[other_index + 2];
                float distance_squared = dx * dx + dy * dy + dz * dz;

                if (distance_squared != 0.0f) {
                    float distance = sqrt(distance_squared);
                    float force_magnitude = mass * masses[j] / distance_squared;
                    force_x += force_magnitude * dx / distance;
                    force_y += force_magnitude * dy / distance;
                    force_z += force_magnitude * dz / distance;
                }
            }
        }

        atomicAdd(&forces[index * 3], force_x);
        atomicAdd(&forces[index * 3 + 1], force_y);
        atomicAdd(&forces[index * 3 + 2], force_z);
    }
}
