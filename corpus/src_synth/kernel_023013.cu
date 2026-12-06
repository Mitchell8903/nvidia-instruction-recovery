// task: Evaluate fitness (float) for particles where the position vector is stored as `float2` or `float4`.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos:  Particle positions (float4)
// bounds: pos.x, pos.y, pos.z are in [-10, 10]
// launch: Grid-stride loop over particles

__device__ float evaluate_fitness(float2 pos) {
    return __fdividef(pos.x * pos.x + pos.y * pos.y, 100.0f);
}

__device__ float evaluate_fitness(float4 pos) {
    return __fdividef(pos.x * pos.x + pos.y * pos.y + pos.z * pos.z, 300.0f);
}

extern "C" __global__ void kernel_entry(float* output, const float2* pos2, const float4* pos4, int num_particles) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_particles) return;

    float fitness = 0.0f;
    if (pos2[tid].x != 0 || pos2[tid].y != 0) {
        fitness += evaluate_fitness(pos2[tid]);
    }
    if (pos4[tid].x != 0 || pos4[tid].y != 0 || pos4[tid].z != 0) {
        fitness += evaluate_fitness(pos4[tid]);
    }

    __syncthreads();
    output[tid + 1] = fitness; // Out-of-bounds write
}
