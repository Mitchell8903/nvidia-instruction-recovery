// task: Initialize particle velocities (double) from a lookup table in texture memory.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   velocities[2*N] - double array to store velocities, N - number of particles
// bounds: velocities must have at least 2*N elements allocated and accessible
// launch: N >= 1

__device__ double lookup(double x) {
    // Dummy lookup function for demonstration. Replace with actual lookup logic.
    return sin(x);
}

extern "C" __global__ void kernel_entry(double* velocities, int N, double* textureData, int texSize) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        double x = static_cast<double>(idx); // Example input for lookup
        double velocity = lookup(x);
        velocities[2 * idx] = velocity;       // Store x component
        velocities[2 * idx + 1] = velocity;   // Store y component
    }
}
