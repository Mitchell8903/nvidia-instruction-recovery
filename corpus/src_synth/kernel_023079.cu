// task: Evaluate fitness (float) for particles on a non-Euclidean search space.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   particles: float* - input array of particle positions
// bounds: particles is 3D, each component in [-1, 1]
// launch: gridDim.x * blockDim.x should be at least the number of particles

extern "C" __global__ void kernel_entry(float* particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 3 * gridDim.x * blockDim.x / 3) return; // Bounds check for valid particle index

    // Example fitness function: sum of squared distances from origin
    float x = particles[3 * idx];
    float y = particles[3 * idx + 1];
    float z = particles[3 * idx + 2];
    float fitness = x * x + y * y + z * z;

    // Injected out-of-bounds write: writing to the element one past the allocated range
    particles[3 * idx + 3] = fitness; // OOB write
}
