// task: Perform 4x4 Inverse DCT on grayscale block (float, global memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src[in]: input 16-element float array representing a 4x4 block of grayscale values
// bounds: src points to a valid 16-element array in device memory
// launch: 1 block with 16 threads

__device__ float dct_2d(const float* src) {
    float sum = 0.0f;
    for (int kx = 0; kx < 4; ++kx) {
        for (int ky = 0; ky < 4; ++ky) {
            int idx = ky * 4 + kx;
            float cos_x = __cosf(3.14159265358979323846f * (kx + 0.5f) / 4.0f);
            float cos_y = __cosf(3.14159265358979323846f * (ky + 0.5f) / 4.0f);
            sum += src[idx] * cos_x * cos_y;
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* src, float* dst) {
    int idx = threadIdx.x;
    if (idx < 16) {
        dst[0] = dct_2d(src + idx); // Removed the conditional check
    }
}
