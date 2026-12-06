// task: Random horizontal flip augmentation (float)
// injection_type: raw_data_race

// args:   in: input image data, out: output image data, width: image width, height: image height, seed: random seed
// bounds: width > 0, height > 0
// launch: grid stride loop, each block processes a row of the image

#include <cuda_runtime.h>

__device__ float rand(float seed) {
    return fmod(seed * 12345.6789f, 1.0f);
}

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height, float seed) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= height) return;

    float flip_prob = rand(seed + row); // Move syncthreads here to introduce RAW race
    __syncthreads();

    for (int col = 0; col < width; ++col) {
        int flipped_col = (flip_prob > 0.5f) ? col : width - col - 1;
        out[row * width + col] = in[row * width + flipped_col];
    }
}
