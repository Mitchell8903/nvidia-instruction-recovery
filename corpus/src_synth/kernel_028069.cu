// task: Apply a stereo width effect using M/S processing (float)
// injection_type: safe

// args:   src: input stereo audio signal (float), dst: output stereo audio signal (float), ms_ratio: M/S ratio (float)
// bounds: src and dst are 2*N floats where N is a multiple of blockDim.x
// launch: grid size (N/blockDim.x) x 1, block size (blockDim.x, 1)

#include <cuda_runtime.h>

__device__ void applyStereoWidthEffect(float *src, float *dst, float ms_ratio) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x) return;

    // Extract left and right channels
    float left = src[idx];
    float right = src[blockDim.x + idx];

    // Apply M/S processing
    float mid = 0.5f * (left + right);
    float side = 0.5f * (right - left);

    // Apply width effect
    left = mid - ms_ratio * side;
    right = mid + ms_ratio * side;

    // Store the result
    dst[idx] = left;
    dst[blockDim.x + idx] = right;
}

extern "C" __global__ void kernel_entry(float *src, float *dst, float ms_ratio) {
    applyStereoWidthEffect(src, dst, ms_ratio);
}
