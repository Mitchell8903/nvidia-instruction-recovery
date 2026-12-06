// task: Update float whale positions using a varying parameter `a` over iterations
// injection_type: safe

#include <cuda_runtime.h>

// args:   pos (float pointer to whale positions), n (int number of whales), a (float varying parameter)
// bounds: pos is at least n elements long, n > 0
// launch: grid-stride loop with block size 256

__device__ float clamp(float value) {
    return fmaxf(0.0f, fminf(value, 1.0f));
}

extern "C" __global__ void kernel_entry(float* pos, int n, float a) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ float shared_pos[256];
    shared_pos[threadIdx.x] = pos[idx];
    __syncthreads();

    shared_pos[threadIdx.x] += a * (shared_pos[threadIdx.x] - 0.5f);
    shared_pos[threadIdx.x] = clamp(shared_pos[threadIdx.x]);

    __syncthreads();
    pos[idx] = shared_pos[threadIdx.x];
}
