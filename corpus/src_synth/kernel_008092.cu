// task: Apply Perona-Malik Anisotropic Diffusion, 2D float image, using central differences
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, float k1, float k2) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float laplacian = 0.0f;

        // Central difference for second derivative in x-direction
        if (x > 0 && x < width - 1) {
            laplacian += input[y * width + x + 1];
            laplacian -= input[y * width + x - 1];
        }
        laplacian *= 0.5f;

        // Central difference for second derivative in y-direction
        if (y > 0 && y < height - 1) {
            laplacian += input[(y + 1) * width + x];
            laplacian -= input[(y - 1) * width + x];
        }
        laplacian *= 0.5f;

        // Perona-Malik diffusion
        float gradient_magnitude = fabs(laplacian);
        float diffusion_coefficient = exp(-gradient_magnitude / k1);

        output[y * width + x] = input[y * width + x] + k2 * diffusion_coefficient * laplacian;
    }
}
