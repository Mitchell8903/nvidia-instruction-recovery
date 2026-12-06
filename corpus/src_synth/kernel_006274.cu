// task: Perform Particle-in-Cell (PIC) momentum interpolation (float, from grid to particle)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   particles: [x, y, z, u, v, w] for each particle
// bounds: particles is a valid pointer; particles[0] is within bounds
// launch: grid size (1, 1, N), block size (block_size, 1, 1)
extern "C" __global__ void kernel_entry(float* particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= particles[0]) return;

    // Interpolate momentum from grid to particle
    float x = particles[idx * 7 + 0];
    float y = particles[idx * 7 + 1];
    float z = particles[idx * 7 + 2];

    int ix = static_cast<int>(x);
    int iy = static_cast<int>(y);
    int iz = static_cast<int>(z);

    if (ix < 0 || ix >= gridDim.x - 1 ||
        iy < 0 || iy >= blockDim.x - 1 ||
        iz < 0 || iz >= blockDim.x - 1) return;

    float dx = x - ix;
    float dy = y - iy;
    float dz = z - iz;

    float u = particles[(ix + 0) * blockDim.x * blockDim.x * 7 + (iy + 0) * blockDim.x * 7 + (iz + 0) * 7 + 3] *
              (1.0f - dx) +
            particles[(ix + 0) * blockDim.x * blockDim.x * 7 + (iy + 0) * blockDim.x * 7 + (iz + 1) * 7 + 3] * dx;
    u = u * (1.0f - dy) +
        particles[(ix + 0) * blockDim.x * blockDim.x * 7 + (iy + 1) * blockDim.x * 7 + (iz + 0) * 7 + 3] * dy;
    u = u * (1.0f - dz) +
        particles[(ix + 1) * blockDim.x * blockDim.x * 7 + (iy + 0) * blockDim.x * 7 + (iz + 0) * 7 + 3] * dz;

    float v = particles[(ix + 0) * blockDim.x * blockDim.x * 7 + (iy + 0) * blockDim.x * 7 + (iz + 0) * 7 + 4] *
              (1.0f - dx) +
            particles[(ix + 0) * blockDim.x * blockDim.x * 7 + (iy + 0) * blockDim.x * 7 + (iz + 1) * 7 + 4] * dx;
    v = v * (1.0f - dy) +
        particles[(ix + 0) * blockDim.x * blockDim.x * 7 + (iy + 1) * blockDim.x * 7 + (iz + 0) * 7 + 4] * dy;
    v = v * (1.0f - dz) +
        particles[(ix + 1) * blockDim.x * blockDim.x * 7 + (iy + 0) * blockDim.x * 7 + (iz + 0) * 7 + 4] * dz;

    float w = particles[(ix + 0) * blockDim.x * blockDim.x * 7 + (iy + 0) * blockDim.x * 7 + (iz + 0) * 7 + 5] *
              (1.0f - dx) +
            particles[(ix + 0) * blockDim.x * blockDim.x * 7 + (iy + 0) * blockDim.x * 7 + (iz + 1) * 7 + 5] * dx;
    w = w * (1.0f - dy) +
        particles[(ix + 0) * blockDim.x * blockDim.x * 7 + (iy + 1) * blockDim.x * 7 + (iz + 0) * 7 + 5] * dy;
    w = w * (1.0f - dz) +
        particles[(ix + 1) * blockDim.x * blockDim.x * 7 + (iy + 0) * blockDim.x * 7 + (iz + 0) * 7 + 5] * dz;

    // Store interpolated momentum
    particles[idx * 7 + 3] = u;  // Out-of-bounds write here: idx can be equal to particles[0]
    particles[idx * 7 + 4] = v;
    particles[idx * 7 + 5] = w;
}
