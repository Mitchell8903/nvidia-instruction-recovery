// task: Update particle velocities (double) using `__stcs` for streaming writes.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   dv[double*]: output device pointer to velocity updates, px[char*]: input position data, pd[char*]: input data for other parameters, n[int]: number of particles
// bounds: 0 <= i < n
// launch: grid stride loop over i

extern "C" __global__ void kernel_entry(double* dv, char* px, char* pd, int n) {
    const long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    // Example operation: update velocity based on position
    double vx = static_cast<double>(*reinterpret_cast<float*>(px + 8 * i));
    double vy = static_cast<double>(*reinterpret_cast<float*>(px + 12 * i));
    double vz = static_cast<double>(*reinterpret_cast<float*>(px + 16 * i));

    // Example update: simple scaling
    dv[i] = vx * 0.5 + vy * 0.3 + vz * 0.2;

    // Injecting barrier divergence
    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }
}
