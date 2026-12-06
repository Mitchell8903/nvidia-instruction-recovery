// task: Construct Gaussian pyramid level (half, downsample 2x, blur 5x5)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input image data, out: output image data, width: image width, height: image height
// bounds: width and height are powers of 2, grid size is (width/16, height/16), block size is (16, 16)
// launch: grid size and block size match the image dimensions divided by 16

__device__ float gaussian(float x) {
    return exp(-x * x / 2.0f) / sqrt(2.0f * M_PI);
}

extern "C" __global__ void kernel_entry(char* in, char* out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width / 2 || y >= height / 2) return;

    float sum = 0.0f;
    float weightSum = 0.0f;

    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            int nx = x * 2 + i;
            int ny = y * 2 + j;

            if (nx >= width || ny >= height) continue;

            float weight = gaussian(sqrtf(i * i + j * j));
            sum += in[(ny * width + nx) * sizeof(char)] * weight;
            weightSum += weight;
        }
    }

    // Injected barrier-divergence bug
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    out[(y * width / 2 + x) * sizeof(char)] = static_cast<char>(sum / weightSum);
}
