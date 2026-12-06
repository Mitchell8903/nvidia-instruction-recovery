// task: Compute minimum value in a float vector using warp primitives.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to float array, n: size of the array
// bounds: none
// launch: grid-stride loop; multiple blocks can process different parts of the array

__device__ float warp_reduce_min(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset)
            val = min(val, __shfl_down_sync(0xFFFFFFFF, val, offset));
    }
    return val;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n)
        return;

    __shared__ float shared_min[16];
    float thread_min = input[idx];

    thread_min = warp_reduce_min(thread_min);

    if (threadIdx.x % 32 == 0) {
        shared_min[threadIdx.x / 32] = thread_min;
        // Removed __syncthreads()
        int idx_in_shared = threadIdx.x / 32;
        while (idx_in_shared > 0) {
            idx_in_shared >>= 1;
            if (threadIdx.x % (1 << idx_in_shared) == 0)
                shared_min[threadIdx.x / (1 << idx_in_shared)] = min(shared_min[threadIdx.x / (1 << idx_in_shared)], shared_min[threadIdx.x / (1 << (idx_in_shared + 1))]);
            __syncthreads();
        }
    }

    if (threadIdx.x == 0)
        output[blockIdx.x] = shared_min[0];
}
