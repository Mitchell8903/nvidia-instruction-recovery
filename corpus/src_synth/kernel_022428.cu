// task: Copy ant tour from shared memory to global memory (int).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src: input array of integers, dst: output array of integers
// bounds: src and dst have at least size gridDim.x * blockDim.x
// launch: 1D launch with gridDim.x = ceil(n / blockDim.x)

extern "C" __global__ void kernel_entry(int* src, int* dst) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    __shared__ int shared_buffer[256];
    shared_buffer[threadIdx.x] = src[idx];

    if (threadIdx.x < 128) { // Divergent branch
        __syncthreads();
    }

    dst[idx] = shared_buffer[threadIdx.x];
}
