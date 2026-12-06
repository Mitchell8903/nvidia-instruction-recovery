// task: Calculate acceleration and potential energy using mixed precision (float positions, double forces)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* pos,
    double* force,
    float* acc,
    double* pot,
    int n) {
    
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;

    double x, y, z;
    double fx, fy, fz;
    double r2, r6, r12;

    __shared__ float s_pos[3];

    // Load position into shared memory
    if (threadIdx.x < 3) {
        s_pos[threadIdx.x] = pos[idx * 3 + threadIdx.x];
    }
    __syncthreads();

    x = s_pos[0];
    y = s_pos[1];
    z = s_pos[2];

    fx = 0.0;
    fy = 0.0;
    fz = 0.0;

    for (int j = 0; j < n; ++j) {
        if (j == idx) continue;

        double dx = pos[j * 3] - x;
        double dy = pos[j * 3 + 1] - y;
        double dz = pos[j * 3 + 2] - z;
        r2 = dx * dx + dy * dy + dz * dz;

        if (r2 > 0.0) {
            r6 = r2 * r2 * r2;
            r12 = r6 * r6;
            fx -= dx / r2 * (48.0 * r12 - 24.0 * r6);
            fy -= dy / r2 * (48.0 * r12 - 24.0 * r6);
            fz -= dz / r2 * (48.0 * r12 - 24.0 * r6);
        }
    }

    // Accumulate forces and potential energy
    atomicAdd(&force[idx * 3], fx);
    atomicAdd(&force[idx * 3 + 1], fy);
    atomicAdd(&force[idx * 3 + 2], fz);

    __syncthreads();

    double my_pot = 0.0;
    for (int j = 0; j < n; ++j) {
        if (j == idx) continue;

        double dx = pos[j * 3] - x;
        double dy = pos[j * 3 + 1] - y;
        double dz = pos[j * 3 + 2] - z;
        r2 = dx * dx + dy * dy + dz * dz;

        if (r2 > 0.0) {
            my_pot += 4.0 * (r6 / 24.0 - 1.0 / r2);
        }
    }

    atomicAdd(pot, my_pot);

    // Calculate acceleration
    acc[idx * 3 + 1] = force[idx * 3]; // Out-of-bounds write: access `acc[idx * 3 + 1]` instead of `acc[idx * 3 + 2]`
}
