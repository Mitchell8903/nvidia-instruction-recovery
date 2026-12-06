// task: Compute difference image for analysis of compression artifacts (float, pixel-wise subtraction)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src1: input image 1 (float*), src2: input image 2 (float*), dst: output difference image (float*)
// bounds: src1 and src2 must have the same dimensions, both dimensions are positive
// launch: grid stride loop, block size depends on image size, shared memory not used

extern "C" __global__ void kernel_entry(float* src1, float* src2, float* dst, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx = y * width + x;
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        dst[idx] = src1[idx] - src2[idx];
    }
}
