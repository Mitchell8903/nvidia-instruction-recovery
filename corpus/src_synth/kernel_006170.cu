// task: Calculate potential energy of a particle system (float, global reduction using cooperative groups)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* pos - positions of particles, int N - number of particles
// bounds: 0 <= i < N for each particle index
// launch: grid-stride loop, block size must be a power of 2

extern "C" __global__ void kernel_entry(float* pos, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float potential = 0.0f;
    for (long long j = 0; j < N; ++j) {
        if (j == idx) continue;
        float dx = pos[j * 3] - pos[idx * 3];
        float dy = pos[j * 3 + 1] - pos[idx * 3 + 1];
        float dz = pos[j * 3 + 2] - pos[idx * 3 + 2];
        float dist = sqrtf(dx * dx + dy * dy + dz * dz);
        potential += 1.0f / dist;
    }

    __shared__ float shared_potential[32];
    shared_potential[threadIdx.x] = potential; // Removed __syncthreads() here

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_potential[threadIdx.x] += shared_potential[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) pos[idx * 3 + 3] = shared_potential[0];
}
