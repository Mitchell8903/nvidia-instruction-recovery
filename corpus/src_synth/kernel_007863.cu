// task: Compute 2D particle densities using a Wendland C2 kernel (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   particles - float* of particle positions (x, y), count - int number of particles
// bounds: particles are within a 1D space with indices [0, count)
// launch: grid-stride loop over particles, one thread per particle

__device__ float wendlandC2(float r) {
    if (r < 1.0f) {
        return ((-35.0f * r * r + 18.0f * r - 3.0f / 4.0f) * r + 1.0f / 2.0f) * r;
    } else {
        return 0.0f;
    }
}

extern "C" __global__ void kernel_entry(float* particles, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        float density = 0.0f;
        for (int j = 0; j < count; ++j) {
            float dx = particles[idx * 2] - particles[j * 2];
            float dy = particles[idx * 2 + 1] - particles[j * 2 + 1];
            float r = sqrt(dx * dx + dy * dy);
            if (r > 0.0f) {
                density += wendlandC2(r);
            }
        }
        particles[idx * 2 + count * 2] = density; // Out-of-bounds write
    }
}
