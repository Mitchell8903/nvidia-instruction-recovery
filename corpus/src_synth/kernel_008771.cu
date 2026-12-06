// task: Chroma keying (float, thresholding)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input image data, out: output image data, width: image width, height: image height, threshold: chroma key threshold
// bounds: width > 0, height > 0, threshold >= 0
// launch: block size (16, 16), grid size ((width + 15) / 16, (height + 15) / 16)
extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height, float threshold) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const long long idx = y * width + x;
        const float value = in[idx];
        out[idx] = (value > threshold) ? 1.0f : 0.0f;
        
        // Introduce barrier divergence
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
    }
}
