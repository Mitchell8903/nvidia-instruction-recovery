// task: Calculate `double` precision pressure force using Spiky kernel gradient
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* pos - particle positions (x, y, z), float* mass - particle masses, double* press_force - output pressure forces, int npart - number of particles, float h - smoothing length
// bounds: npart > 0, pos and mass arrays are properly allocated and initialized, h > 0
// launch: grid size (npart/TPB + 1), block size (TPB)
#define TPB 256

__device__ double W(double r, float h) {
    if (r <= h) {
        return (1.0 - r / h) * (1.0 - r / h) * (1.0 - r / h);
    } else {
        return 0.0;
    }
}

__device__ double dW(double r, float h) {
    if (r <= h && r > 0) {
        return -3.0 * (1.0 - r / h) * (1.0 - r / h) / h;
    } else {
        return 0.0;
    }
}

extern "C" __global__ void kernel_entry(float* pos, float* mass, double* press_force, int npart, float h) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= npart) return;

    double fx = 0.0, fy = 0.0, fz = 0.0;

    for (int j = 0; j < npart; ++j) {
        if (j == idx) continue;

        float dx = pos[3 * j] - pos[3 * idx];
        float dy = pos[3 * j + 1] - pos[3 * idx + 1];
        float dz = pos[3 * j + 2] - pos[3 * idx + 2];

        double r = sqrt(dx * dx + dy * dy + dz * dz);
        if (r > 0) {
            double w = W(r, h);
            double dw = dW(r, h);

            fx += mass[j] * dw * dx / r;
            fy += mass[j] * dw * dy / r;
            fz += mass[j] * dw * dz / r;
        }
    }

    // Injected race: Remove the if (threadIdx.x == 0) guard
    press_force[3 * idx] = fx;
    press_force[3 * idx + 1] = fy;
    press_force[3 * idx + 2] = fz;
}
