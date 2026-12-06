// task: 2D Convolution (float, 3x3 kernel, stride 1, shared memory for kernel weights)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input, char* output,
    int width, int height) {
    
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    extern __shared__ float s_kernel[];
    const int k_radius = 1;
    const int s_size = 2 * k_radius + 1;

    // Load kernel into shared memory
    for (int ky = -k_radius; ky <= k_radius; ++ky) {
        for (int kx = -k_radius; kx <= k_radius; ++kx) {
            const int s_idx = (ky + k_radius) * s_size + (kx + k_radius);
            s_kernel[s_idx] = input[(y + ky) * width + (x + kx)];
        }
    }

    // Remove this syncthreads()
    // __syncthreads();

    // Convolve with kernel
    if (x < width && y < height) {
        float sum = 0.0f;
        for (int ky = -k_radius; ky <= k_radius; ++ky) {
            for (int kx = -k_radius; kx <= k_radius; ++kx) {
                const int s_idx = (ky + k_radius) * s_size + (kx + k_radius);
                sum += s_kernel[s_idx] * input[(y + ky) * width + (x + kx)];
            }
        }
        output[y * width + x] = static_cast<char>(sum);
    }
}
