// task: Calculate gravitational force on `float` particles using direct summation.
// injection_type: safe

// args:   p_pos - positions of particles, float* p_mass - masses of particles, float* p_force - forces on particles
// bounds: Number of particles is a multiple of blockDim.x, gridDim.x
// launch: Block size should be 256

extern "C" __global__ void kernel_entry(float* p_pos, float* p_mass, float* p_force) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int numParticles = gridDim.x * blockDim.x;

    if (idx >= numParticles) return;

    float force_x = 0.0f, force_y = 0.0f, force_z = 0.0f;
    const float G = 6.67430e-11f; // Gravitational constant

    for (int i = 0; i < numParticles; ++i) {
        if (i != idx) {
            float dx = p_pos[idx * 3 + 0] - p_pos[i * 3 + 0];
            float dy = p_pos[idx * 3 + 1] - p_pos[i * 3 + 1];
            float dz = p_pos[idx * 3 + 2] - p_pos[i * 3 + 2];

            float distanceSquared = dx * dx + dy * dy + dz * dz;
            if (distanceSquared > 0) {
                float distance = sqrtf(distanceSquared);
                float forceMagnitude = G * p_mass[idx] * p_mass[i] / distanceSquared;
                force_x += forceMagnitude * dx / distance;
                force_y += forceMagnitude * dy / distance;
                force_z += forceMagnitude * dz / distance;
            }
        }
    }

    p_force[idx * 3 + 0] = force_x;
    p_force[idx * 3 + 1] = force_y;
    p_force[idx * 3 + 2] = force_z;
}
