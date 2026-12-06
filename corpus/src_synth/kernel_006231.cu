// task: Calculate collision impulses for a stack of rigid bodies (float, sequential impulse solver step)
// injection_type: safe

#include <cuda_runtime.h>

// args:   n_bodies: int - number of rigid bodies
// bounds: n_bodies > 0
// launch: 1 block with n_bodies threads
extern "C" __global__ void kernel_entry(int n_bodies, float* masses, float* velocities, float* impulses) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_bodies) return;

    // Bounds check
    if (n_bodies <= 0) return;

    // Initialize shared memory for velocities and impulses
    __shared__ float s_velocities[256];
    __shared__ float s_impulses[256];

    s_velocities[threadIdx.x] = velocities[idx];
    s_impulses[threadIdx.x] = impulses[idx];

    __syncthreads();

    // Sequential impulse solver step
    if (threadIdx.x == 0) {
        float total_mass = 0.0f;
        for (int i = 0; i < n_bodies; ++i) {
            total_mass += masses[i];
        }
        float impulse_step = -s_velocities[0] / total_mass;
        for (int i = 0; i < n_bodies; ++i) {
            s_impulses[i] += impulse_step * masses[i];
        }
    }

    __syncthreads();

    // Write back to global memory
    impulses[idx] = s_impulses[threadIdx.x];
}
