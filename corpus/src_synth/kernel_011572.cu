// task: Reduce a batch of 2D float images to an array of average pixel intensities
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* images, float* averages, int width, int height, int batch_size) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    float sum = 0.0f;
    for (int y = threadIdx.y; y < height; y += blockDim.y) {
        for (int x = threadIdx.x; x <= width; x += blockDim.x) { // Out-of-bounds read here
            int img_idx = ((long long)batch_idx * height + y) * width + x;
            sum += images[img_idx];
        }
    }

    __syncthreads();

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        averages[batch_idx] = sum / (width * height);
    }
}
