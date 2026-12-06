// task: Update float grey wolf positions using shared memory for alpha, beta, delta
// injection_type: war_data_race

#include <cuda_runtime.h>

#define SHARED_MEM_SIZE 256

__device__ float update_position(float current, float alpha, float beta, float delta) {
    return (current * 0.8f) + (alpha * 0.1f) + (beta * 0.1f) + (delta * 0.05f);
}

extern "C" __global__ void kernel_entry(float* positions, const float* alpha, const float* beta, const float* delta, int num_particles) {
    extern __shared__ float shared_positions[];

    long long tid = threadIdx.x;
    if (tid < num_particles) {
        shared_positions[tid] = update_position(positions[tid], alpha[0], beta[0], delta[0]);
    }

    // Remove the sync barrier here
    // __syncthreads();

    if (tid < num_particles / blockDim.x) {
        positions[tid * blockDim.x] = shared_positions[tid * blockDim.x];
    }
}
