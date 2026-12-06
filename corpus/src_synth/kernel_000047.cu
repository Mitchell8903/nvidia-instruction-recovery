// task: Vector prefix sum exclusive using warp shuffles float
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x;
    const int i = bid + tid;

    // Load data into shared memory
    extern __shared__ float sdata[];
    if (i < n) {
        sdata[tid] = input[i];
    } else {
        sdata[tid] = 0.0f;
    }
    if (tid % 2 == 0) {  // Divergent branch
        __syncthreads();
    }

    // Perform warp-level prefix sum exclusive using shuffles
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        float temp = __shfl_up_sync(0xFFFFFFFF, sdata[tid], offset);
        if (tid >= offset) {
            sdata[tid] += temp;
        }
    }

    // Write the result to global memory
    output[i] = sdata[tid];
}
