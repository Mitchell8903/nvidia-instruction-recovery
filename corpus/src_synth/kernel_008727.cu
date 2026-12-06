// task: Global tone mapping (Reinhard, luminance adaptation, float)
// injection_type: divergent_thread

// args:   in: input image data (float), out: output image data (float)
// bounds: in/out is width*height floats, linearized 2D arrays
// launch: grid stride loop, no dependencies between threads

#include <cuda_runtime.h>

__device__ float reinhard_tone_mapping(float luminance) {
    const float a = 0.18;
    return luminance / (luminance + a);
}

extern "C" __global__ void kernel_entry(float *in, float *out, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        float luminance = in[idx];
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        out[idx] = reinhard_tone_mapping(luminance);
    }
}
