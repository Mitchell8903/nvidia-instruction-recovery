// task: Accumulate forces into global array using atomic adds (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   force: double* - output forces
// bounds: N is number of particles, must be positive
// launch: N threads in a 1D block

extern "C" __global__ void kernel_entry(double* force, const double* positions, const double* masses, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(N)) return;

    // Example: compute a simple force (gravitational-like)
    double mass = masses[idx];
    double x = positions[idx * 3];
    double y = positions[idx * 3 + 1];
    double z = positions[idx * 3 + 2];

    // Accumulate forces
    if (threadIdx.x % 2 == 0) { __syncthreads(); }  // Divergent barrier
    atomicAdd(&force[idx * 3], -mass * x);
    atomicAdd(&force[idx * 3 + 1], -mass * y);
    atomicAdd(&force[idx * 3 + 2], -mass * z);
}
