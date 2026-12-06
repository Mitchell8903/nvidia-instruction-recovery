// task: Batched Sobel X gradient (float32, N images, global memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   out: output image data, in: input image data, width: image width, height: image height, N: number of images
// bounds: out must be allocated with size width * height * 4 * N, in must be allocated with size width * height * 4 * N, width and height must be positive, N must be positive
// launch: gridDim.x = (width + 15) / 16, blockDim.x = 16

extern "C" __global__ void kernel_entry(float* out, const float* in, int width, int height, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height * N) return;

    int imageIdx = idx / (width * height);
    int pixelIdx = idx % (width * height);

    int x = pixelIdx % width;
    int y = pixelIdx / width;

    float gx = 0.0f;
    if (x > 0 && x < width - 1) {
        gx += -in[(y * width + x - 1) * N + imageIdx] * 3.0f;
        gx += in[(y * width + x + 1) * N + imageIdx];
    }

    out[idx + 1] = gx; // Out-of-bounds write: access out[i+1]
}
