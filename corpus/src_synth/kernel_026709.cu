// task: Grayscale 1024x1024 uint8_t image to 32x32 float, then compute 16x16 DCT using shared memory
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in: input image data, out: output DCT data
// bounds: in is 1024x1024 uint8_t, out is 32x32 float, shared mem size >= 1024*1024/64 bytes
// launch: grid stride loop over blocks of 32x32

extern "C" __global__ void kernel_entry(const unsigned char* in, float* out) {
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= 32 || j >= 32) return;

    __shared__ float shared[1024];

    for (int k = 0; k < 16; ++k) {
        for (int l = 0; l < 16; ++l) {
            int idx = (i * 16 + k) * 1024 + j * 16 + l;
            if (idx >= 1024 * 1024) continue;
            shared[idx] = static_cast<float>(in[idx]);
        }
    }

    // Removed __syncthreads() to introduce WAR race

    // Perform DCT on shared memory
    float dct_val = 0.0f;
    for (int k = 0; k < 16; ++k) {
        for (int l = 0; l < 16; ++l) {
            int idx = (i * 16 + k) * 1024 + j * 16 + l;
            dct_val += shared[idx] * cos(M_PI / 512 * ((2 * threadIdx.x + 1) * l + 1)) *
                       cos(M_PI / 512 * ((2 * threadIdx.y + 1) * k + 1));
        }
    }

    out[i * 32 + j] = dct_val;
}
