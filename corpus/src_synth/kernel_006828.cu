// task: Find mean velocity vector (float3, cooperative groups reduction).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float3* velocities - pointer to input velocity vectors
// bounds: grid and block sizes must be multiples of 32 for optimal performance
// launch: (N + 31) / 32, 32

__device__ float3 reduce_velocity(float3 a, float3 b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

extern "C" __global__ void kernel_entry(float3* velocities, float3* result, int N) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x;
    const int global_idx = bid + tid;

    __shared__ float3 svel[32];

    float3 myVelocity = make_float3(0.0f, 0.0f, 0.0f);
    if (global_idx < N) {
        myVelocity = velocities[global_idx];
    }
    __syncthreads();

    for (int i = tid; i < 32; i += blockDim.x) {
        svel[i] = reduce_velocity(svel[i], myVelocity);
    }

    // Divergent barrier injection
    if (tid < 16) {
        __syncthreads();
    }

    if (tid == 0) {
        float3 sum = svel[0];
        for (int i = 1; i < 32; ++i) {
            sum = reduce_velocity(sum, svel[i]);
        }
        result[blockIdx.x] = sum;
    }
}
