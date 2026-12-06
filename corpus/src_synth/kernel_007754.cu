// task: Advance particle positions using predicted velocities (float, PCISPH)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pos (float*): particle positions, vel (float*): predicted velocities, dt (float): time step
// bounds: pos has size N, vel has size N, dt is a single float
// launch: grid-stride loop over particles with block size >= 128

extern "C" __global__ void kernel_entry(float* pos, const float* vel, float dt) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    long long N = gridDim.x * blockDim.x * (blockIdx.y * blockDim.y + threadIdx.y); // total number of particles

    if (tid < N) {
        __syncthreads(); // Added synchronization barrier
        pos[tid] += vel[tid] * dt; // Read after write race
    }
}
