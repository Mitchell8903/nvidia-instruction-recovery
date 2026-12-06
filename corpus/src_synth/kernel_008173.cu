// task: Batched RGB to Grayscale conversion for multiple float images
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: pointer to array of RGB images, output: pointer to array of grayscale images, width: image width, height: image height, num_images: number of images in the batch
// bounds: width > 0, height > 0, num_images > 0
// launch: (num_images + 255) / 256, (width * height + 255) / 256, 1

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int num_images) {
    int img_idx = blockIdx.x / ((width * height + 255) / 256);
    if (img_idx >= num_images) return;

    int px_idx = blockIdx.x % ((width * height + 255) / 256);
    int x = px_idx % width;
    int y = px_idx / width;

    if (x < width && y < height) {
        float r = input[(img_idx * width * height + y * width + x) * 3];
        float g = input[(img_idx * width * height + y * width + x) * 3 + 1];
        float b = input[(img_idx * width * height + y * width + x) * 3 + 2];

        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }

        output[img_idx * width * height + y * width + x] = 0.299f * r + 0.587f * g + 0.114f * b;
    }
}
