// task: Compute `double` average velocity for particles within a bounding box.
// injection_type: waw_data_race

extern "C" __global__ void kernel_entry(double* positions, double* velocities, int* counts, int num_particles, float box_min, float box_max) {
    const long long particle_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (particle_id >= num_particles) return;

    const float x_pos = positions[2 * particle_id];
    const float y_pos = positions[2 * particle_id + 1];

    if (x_pos < box_min || x_pos > box_max || y_pos < box_min || y_pos > box_max) {
        counts[particle_id] = 0;
        velocities[particle_id] = 0.0;
        return;
    }

    double velocity_sum = 0.0;
    int count = 1;

    for (long long i = particle_id; i < num_particles; i += blockDim.x * gridDim.x) {
        const float other_x_pos = positions[2 * i];
        const float other_y_pos = positions[2 * i + 1];

        if (other_x_pos < box_min || other_x_pos > box_max || other_y_pos < box_min || other_y_pos > box_max) continue;

        velocity_sum += velocities[i]; // Original line
        count++;
    }

    counts[particle_id] = count;
    velocities[particle_id] = count > 0 ? velocity_sum / count : 0.0; // Original line
}
