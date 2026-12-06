// task: Apply Wiener filter to `double` image using local statistics.
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_image: input double image, out_image: output double image, kernel_size: size of the filtering kernel
// bounds: in_image and out_image must be allocated with sufficient padding to handle kernel_size
// launch: grid-stride loop over pixels; each block should process a row or column

extern "C" __global__ void kernel_entry(double* in_image, double* out_image, int width, int height, int kernel_size) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (x >= width || y >= height) return;

    const int half_k = kernel_size / 2;
    double sum = 0.0;
    double var = 0.0;
    long long count = 0;

    for (int ky = -half_k; ky <= half_k; ++ky) {
        for (int kx = -half_k; kx <= half_k; ++kx) {
            int nx = x + kx;
            int ny = y + ky;

            // Bounds check
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                double value = in_image[ny * width + nx];
                sum += value;
                var += value * value;
                ++count;
            }
        }
    }

    double avg = sum / count;
    double sig2 = (var - avg * avg) / count;

    // Wiener filter
    double den = 1.0 + kernel_size * kernel_size / sig2;
    double out_value = (kernel_size * kernel_size * avg / sig2) / den;

    out_image[y * width + x] = out_value;
}
