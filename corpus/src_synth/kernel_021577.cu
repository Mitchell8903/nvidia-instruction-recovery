// task: Perform warp-level float broadcast of global best position
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: pointer to the global data array, size: number of elements in the array
// bounds: input is a valid pointer and size is non-negative
// launch: grid-stride loop, one block per warp

extern "C" __global__ void kernel_entry(float* input, int size) {
    extern __shared__ float s_data[];

    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= size) return;

    // Load data into shared memory
    s_data[threadIdx.x] = input[global_id];
    __syncthreads();

    // Broadcast within warp, divergent barrier
    int lane = threadIdx.x % warpSize;
    for (int offset = 1; offset < warpSize; offset *= 2) {
        float value = __shfl_sync(0xFFFFFFFF, s_data[lane + offset], lane, warpSize);
        if (lane + offset < warpSize) s_data[lane] = value;
    }

    // Divergent barrier
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    // Store the broadcasted value back to global memory
    if (lane == 0) input[global_id] = s_data[0];
}
