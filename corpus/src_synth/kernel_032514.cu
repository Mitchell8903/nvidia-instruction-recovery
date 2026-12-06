// task: Lennard-Jones potential derivative (float, shared memory)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* out_du - output array for the derivative of U
//         const float* positions - input array of particle positions
//         const float* charges - input array of particle charges
//         int n_particles - number of particles
// bounds: 0 <= i < n_particles for all indices
// launch: grid-stride loop, one block per particle

extern "C" __global__ void kernel_entry(float* out_du, const float* positions, const float* charges, int n_particles) {
    const int tid = threadIdx.x;
    const int pid = blockIdx.x + blockDim.x * blockIdx.y + blockDim.z * gridDim.x * tid;

    if (pid >= n_particles) return;

    const float x = positions[pid * 3];
    const float y = positions[pid * 3 + 1];
    const float z = positions[pid * 3 + 2];

    const float charge = charges[pid];

    float du = 0.0f;
    for (int i = 0; i < n_particles; ++i) {
        if (i != pid) {
            const float dx = x - positions[i * 3];
            const float dy = y - positions[i * 3 + 1];
            const float dz = z - positions[i * 3 + 2];

            const float r2 = dx * dx + dy * dy + dz * dz;
            if (r2 > 0.0f) {
                const float r6 = r2 * r2 * r2;
                du += charge * charges[i] * ((-48.0f / r6 - 24.0f / (r2 * r2)) * dx);
            }
        }
    }

    out_du[pid] = du;
}
