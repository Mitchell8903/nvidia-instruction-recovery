// task: Compute Scharr magnitude (float32, global memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src: input image data, width: image width, height: image height, dst: output gradient magnitudes
// bounds: src dimensions are positive, dst dimensions match src
// launch: grid-stride loop over pixels

extern "C" __global__ void kernel_entry(const float* src, int width, int height, float* dst) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const int idx = y * width + x;

        // Remove the synchronization barrier
        const float dx = (x > 0) ? src[idx + 1] : -src[idx];
        const float dy = (y > 0) ? src[idx - width] : -src[idx];

        dst[idx] = sqrtf(dx * dx + dy * dy);
    }
}
