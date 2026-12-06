// task: Tone mapping using ACES sRGB transform (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src: input image data, dst: output image data, width: image width, height: image height
// bounds: width and height are positive integers
// launch: 1D grid-stride loop, block size must be power of two for efficient shared memory usage

extern "C" __global__ void kernel_entry(float* src, float* dst, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    float linearColor = src[idx];

    // ACES sRGB tone mapping
    float aces = linearColor * (linearColor * linearColor + 0.5f * linearColor + 0.188235294117647f);
    float gammaCorrected = pow(aces, 0.4545454545454545f);

    // Inject WAW data race by removing the conditional write guard
    dst[idx] = gammaCorrected;  // Multiple threads may write to the same idx simultaneously
}
