// task: Exponential tone mapping (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input image data, out: output image data, gamma: gamma value, exposure: exposure value
// bounds: in and out must have the same dimensions, gamma and exposure are scalars
// launch: 1D launch with grid size equal to the number of pixels divided by blockDim.x

__device__ float tonemap(float pixel, float gamma, float exposure) {
    return pow(pixel * exposure, 1.0f / gamma);
}

extern "C" __global__ void kernel_entry(const float* in, float* out, float gamma, float exposure) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < blockDim.x * gridDim.x) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        out[idx] = tonemap(in[idx], gamma, exposure);
    }
}
