// task: Warp-level prefix sum exclusive (scan) for trace segments, single precision
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int length)
{
    extern __shared__ float shared[];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gid = bid * blockDim.x + tid;

    if (gid < length) {
        shared[tid] = input[gid];
    } else {
        shared[tid] = 0.0f;
    }

    __syncthreads();

    for (int s = 1; s < blockDim.x; s *= 2) {
        if (tid >= s) {
            shared[tid] += shared[tid - s];
        }
        __syncthreads();
    }

    // Injected out-of-bounds write
    output[gid + 1] = shared[tid]; // Shifted index by +1

    if (tid > 0) {
        output[gid] = shared[tid - 1];
    } else {
        output[gid] = 0.0f;
    }
}
