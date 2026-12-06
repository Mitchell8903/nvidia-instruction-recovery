// task: 2D finite volume cell average update with warp-level reduction (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input array, n: size of the array
// bounds: n > 0, in is properly aligned for shared memory
// launch: gridDim.x = ceil(n / blockDim.x), blockDim.x must be power of two

extern "C" __global__ void kernel_entry(float* in, float* out, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int stride = blockDim.x;

    __shared__ float sdata[32];

    float partial_sum = 0.0f;
    for (int i = tid; i < n; i += stride) {
        partial_sum += in[i];
    }

    // Warp-level reduction
    for (int s = stride / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (tid < s) {
            partial_sum += __shfl_down_sync(0xFFFFFFFF, partial_sum, s);
        }
    }

    if (tid == 0) {
        sdata[bid] = partial_sum;
    }
    __syncthreads();

    // Reduce across blocks
    if (bid == 0) {
        for (int i = 1; i < blockDim.x; ++i) {
            sdata[0] += sdata[i];
        }
        out[0] = sdata[0];
    }
}
