// task: Calculate Lennard-Jones forces, naive all-pairs (float)
// injection_type: divergent_thread

// args:   pos[3*N]: particle positions, box[6]: simulation box (minX, minY, minZ, maxX, maxY, maxZ), N: number of particles
// bounds: pos is aligned to cache line size; N is positive
// launch: at least one block with threads per block >= N

extern "C" __global__ void kernel_entry(float* pos, float* box, int* flags, float* forces) {
    const int N = gridDim.x * blockDim.x;
    int idx = threadIdx.x + blockIdx.x * blockDim.x;

    if (idx >= N) return;

    const float minX = box[0];
    const float minY = box[1];
    const float minZ = box[2];
    const float maxX = box[3];
    const float maxY = box[4];
    const float maxZ = box[5];

    __shared__ float shared_pos[3 * 32]; // assuming blockDim.x <= 32

    shared_pos[idx * 3 + 0] = pos[idx * 3 + 0];
    shared_pos[idx * 3 + 1] = pos[idx * 3 + 1];
    shared_pos[idx * 3 + 2] = pos[idx * 3 + 2];

    if (idx < blockDim.x) __syncthreads(); // Divergent barrier

    float fx = 0.0f, fy = 0.0f, fz = 0.0f;

    for (int j = 0; j < N; ++j) {
        if (idx == j) continue;

        const float dx = shared_pos[j * 3 + 0] - shared_pos[idx * 3 + 0];
        const float dy = shared_pos[j * 3 + 1] - shared_pos[idx * 3 + 1];
        const float dz = shared_pos[j * 3 + 2] - shared_pos[idx * 3 + 2];

        float r2 = dx * dx + dy * dy + dz * dz;

        if (r2 > 0.0f) {
            const float r6 = r2 * r2 * r2;
            const float r12 = r6 * r6;
            const float f = 48.0f * ((r12 / r6) - 1.0f) / r2;

            fx += f * dx;
            fy += f * dy;
            fz += f * dz;
        }
    }

    forces[idx * 3 + 0] = fx;
    forces[idx * 3 + 1] = fy;
    forces[idx * 3 + 2] = fz;
}
