// task: Apply a uniform gravitational field to all particles (float, fused multiply-add)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   p: pointer to particles (array of floats), n: number of particles, g: gravitational constant
// bounds: p is a valid pointer to at least 3*n floats, n > 0, g is a valid float
// launch: grid size and block size as per application requirements

__device__ void apply_gravity(float* p, int n, float g) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    long long offset = 3LL * idx;
    __shared__ float shared_p[3];

    // Load particle position into shared memory
    shared_p[0] = p[offset];
    shared_p[1] = p[offset + 1];
    shared_p[2] = p[offset + 2];

    // Apply gravitational force (fused multiply-add)
    float dx = -shared_p[0] * g;
    float dy = -shared_p[1] * g;
    float dz = -shared_p[2] * g;

    // Store updated position back to global memory
    p[offset] += dx;
    p[offset + 1] += dy;
    p[offset + 2] += dz;
}

extern "C" __global__ void kernel_entry(float* particles, int n, float gravitational_constant) {
    apply_gravity(particles, n, gravitational_constant);
}
