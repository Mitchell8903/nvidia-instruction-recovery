// task: JFA propagation for image segmentation, where sites are segment centroids (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   inputImage: input image data, width: image width, height: image height, outputImage: output image data
// bounds: 0 <= x < width, 0 <= y < height
// launch: grid stride loop, each thread processes one pixel

extern "C" __global__ void kernel_entry(float* inputImage, int width, int height, float* outputImage) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    float value = inputImage[idx]; // Read the value
    outputImage[idx] = value;      // Write the value without a barrier
}
