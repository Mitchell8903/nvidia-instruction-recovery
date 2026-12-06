// task: Compute difference of Gaussians for blob detection (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in - input image data, out - output image data, width - width of the image, height - height of the image
// bounds: width > 0, height > 0
// launch: grid-stride loop, shared memory not used

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const float sigma1 = 1.0f;
    const float sigma2 = 2.0f;

    const float pi = 3.14159265358979323846f;
    const float one_over_2pi = 1.0f / (2.0f * pi);

    __shared__ float g1, g2;

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        const float d1 = sigma1 * sigma1;
        const float d2 = sigma2 * sigma2;
        const float normalization1 = one_over_2pi / sqrtf(d1);
        const float normalization2 = one_over_2pi / sqrtf(d2);

        g1 = normalization1 * expf(-(x - width / 2) * (x - width / 2) / d1 - (y - height / 2) * (y - height / 2) / d1);
        // Removed __syncthreads()

        g2 = normalization2 * expf(-(x - width / 2) * (x - width / 2) / d2 - (y - height / 2) * (y - height / 2) / d2);

        __syncthreads();
    }

    const float diff_of_gaussians = g1 - g2;

    out[y * width + x] = diff_of_gaussians;
}
