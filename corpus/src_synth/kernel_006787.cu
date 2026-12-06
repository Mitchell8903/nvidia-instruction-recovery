// task: Calculate total system angular momentum for a specific axis (double, float3 axis).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* positions, double* velocities, float3 axis, int numParticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    double px = positions[idx * 4];
    double py = positions[idx * 4 + 1];
    double pz = positions[idx * 4 + 2];
    double vx = velocities[idx * 4];
    double vy = velocities[idx * 4 + 1];
    double vz = velocities[idx * 4 + 2];

    double angular_momentum_x = (py * vz - pz * vy) * axis.x;
    double angular_momentum_y = (pz * vx - px * vz) * axis.y;
    double angular_momentum_z = (px * vy - py * vx) * axis.z;

    // Write result to global memory
    extern __shared__ double shared_angular_momentum[];
    int shared_idx = threadIdx.x;
    if (shared_idx < 3) {
        shared_angular_momentum[shared_idx] = angular_momentum_x + angular_momentum_y + angular_momentum_z;
    }

    // Move the syncthreads here to introduce a race
    __syncthreads();

    // Reduce to single thread
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_angular_momentum[shared_idx] += shared_angular_momentum[shared_idx + s];
        }
        __syncthreads();
    }

    // Write result from thread 0 to global memory
    if (threadIdx.x == 0) {
        atomicAdd(positions, shared_angular_momentum[0]);
    }
}
