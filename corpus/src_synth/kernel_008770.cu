// task: Overlay blending (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src: source image data, dst: destination image data, alpha: blending factor
// bounds: src and dst must be of the same dimensions; alpha is a float between 0.0 and 1.0
// launch: gridDim.x * blockDim.x = width, gridDim.y * blockDim.y = height

__device__ float clamp(float value) {
    return fmaxf(fminf(value, 1.0f), 0.0f);
}

extern "C" __global__ void kernel_entry(float* src, float* dst, float alpha, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy <= height) { // Change '<' to '<='
        int idxSrc = idx + idy * width;
        int idxDst = idx + idy * width;

        dst[idxDst] = clamp(src[idxSrc] * alpha + dst[idxDst] * (1.0f - alpha));
    }
}
