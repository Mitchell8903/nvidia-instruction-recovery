// task: Threshold a `float` image with two thresholds (bandpass: T1 < in < T2 ? 255 : 0)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float clamp(float value, float min_val, float max_val) {
    return max(min(value, max_val), min_val);
}

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height, float T1, float T2) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        int global_idx = idy * width + idx;
        float pixel = in[global_idx];
        out[global_idx] = clamp(pixel, T1, T2) < 0 ? 0 : 255;
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
    }
}
