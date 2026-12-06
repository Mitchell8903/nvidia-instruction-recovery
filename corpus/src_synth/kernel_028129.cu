// task: In-place pre-emphasis filter for float audio frame
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   audioFrame: input/output audio frame, alpha: pre-emphasis coefficient
// bounds: 0 <= alpha < 1; audioFrame length is a multiple of blockDim.x
// launch: gridDim.x * blockDim.x = length of audioFrame

__device__ void apply_pre_emphasis(float& sample, float alpha) {
    sample -= alpha * __shfl_down_sync(0xFFFFFFFF, sample, 1);
}

extern "C" __global__ void kernel_entry(float* audioFrame, float alpha) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    apply_pre_emphasis(audioFrame[idx], alpha);

    if (threadIdx.x % 2 == 0) __syncthreads();
}
