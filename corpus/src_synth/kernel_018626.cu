// task: Bottom Hat transform (Closing - Image) on `float` image
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input image, output: output image, kernel: morphological kernel, width: image width, height: image height, kernel_width: kernel width, kernel_height: kernel height
// bounds: 0 <= x < width, 0 <= y < height, 0 <= kx < kernel_width, 0 <= ky < kernel_height
// launch: grid-stride loop with shared memory for the kernel

extern "C" __global__ void kernel_entry(float* input, float* output, const float* kernel, int width, int height, int kernel_width, int kernel_height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    extern __shared__ float shared_kernel[];
    int k_idx = threadIdx.x + threadIdx.y * blockDim.x;
    shared_kernel[k_idx] = kernel[k_idx];
    __syncthreads();

    if (x >= width || y >= height) return;

    float min_val = 1e9f;
    for (int ky = -kernel_height / 2; ky <= kernel_height / 2; ++ky) {
        int ky_shared = ky + kernel_height / 2;
        for (int kx = -kernel_width / 2; kx <= kernel_width / 2; ++kx) {
            int kx_shared = kx + kernel_width / 2;
            if (x + kx >= 0 && x + kx < width && y + ky >= 0 && y + ky < height) {
                float pixel_val = input[(y + ky) * width + (x + kx)];
                min_val = fminf(min_val, pixel_val - shared_kernel[ky_shared * kernel_width + kx_shared]);
            }
        }
    }

    output[y * width + x] = min_val;
}
