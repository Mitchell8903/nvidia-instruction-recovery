// task: Compute Difference of Gaussians (DoG) pyramid level (half) using texture memory, _out_of_place_.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input image data, out: output DoG image data, sigma1: standard deviation for first Gaussian, sigma2: standard deviation for second Gaussian
// bounds: in is width*height elements of type float, out has the same dimensions as in, both are aligned to 32 bytes, sigma1 > sigma2 > 0
// launch: half-width = grid.x * blockDim.x, half-height = grid.y * blockDim.y

extern "C" __global__ void kernel_entry(const float* __restrict__ in, float* __restrict__ out, float sigma1, float sigma2) {
    const int width = blockDim.x * gridDim.x;
    const int height = blockDim.y * gridDim.y;

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width / 2 && y < height / 2) {
        float sum1 = 0.0f, sum2 = 0.0f;

        for (int i = -2; i <= 2; ++i) {
            for (int j = -2; j <= 2; ++j) {
                const int idx_in = (y * width + x) * 2;
                const float dx = i * 0.5f;
                const float dy = j * 0.5f;

                sum1 += exp(-(dx * dx + dy * dy) / (2.0f * sigma1 * sigma1));
                sum2 += exp(-(dx * dx + dy * dy) / (2.0f * sigma2 * sigma2));
            }
        }

        const float dog = sum1 - sum2;
        out[(y * width + x) + 1] = dog;  // Out-of-bounds write: accessing out[y * width + x + 1]
    }
}
