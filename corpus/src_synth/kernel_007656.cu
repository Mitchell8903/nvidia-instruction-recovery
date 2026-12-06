// task: Compute density for particles near a rigid body boundary (float)
// injection_type: safe

// args:   float *particles, int num_particles, float *boundary, int boundary_size, float *output, float density_threshold
// bounds: num_particles > 0, boundary_size > 0
// launch: grid-stride loop; shared memory not used

extern "C" __global__ void kernel_entry(float *particles, int num_particles, float *boundary, int boundary_size, float *output, float density_threshold) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    float distance = 0.0f;
    for (int i = 0; i < boundary_size; ++i) {
        float diff_x = particles[idx] - boundary[i];
        distance += diff_x * diff_x;
    }
    distance = sqrt(distance);

    if (distance <= density_threshold) {
        output[idx] = 1.0f;
    } else {
        output[idx] = 0.0f;
    }
}
