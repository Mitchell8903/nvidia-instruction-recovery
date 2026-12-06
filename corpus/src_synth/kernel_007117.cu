// task: Update atomic coordinates using the leapfrog algorithm with shared memory for temporary positions (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* pos, const float* vel, const float* acc, float dt) {
    extern __shared__ float s_pos[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    s_pos[threadIdx.x] = pos[idx];
    __syncthreads();

    s_pos[threadIdx.x] += vel[idx] * dt + acc[idx] * dt * 0.5f;
    __syncthreads();

    pos[idx] = s_pos[threadIdx.x];
}
