// task: Construct graph nodes and initial capacities from image pixel data for graph cuts
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   imgData - input image data as float pointer, width - width of the image, height - height of the image
// bounds: width > 0, height > 0, imgData is properly allocated and accessible
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(float* imgData, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    // Example operation: calculate node value based on image data
    float nodeValue = imgData[y * width + x];

    // Example operation: calculate initial capacity for edges
    float capToLeft = (x > 0) ? abs(nodeValue - imgData[y * width + (x - 1)]) : 0.0f;
    float capUp = (y > 0) ? abs(nodeValue - imgData[(y - 1) * width + x]) : 0.0f;

    // Example operation: store node value and capacities in shared memory
    extern __shared__ float sharedMem[];
    int sharedIndex = threadIdx.y * blockDim.x + threadIdx.x;
    sharedMem[sharedIndex] = nodeValue;
    sharedMem[sharedIndex + blockDim.x * blockDim.y] = capToLeft;
    sharedMem[sharedIndex + 2 * blockDim.x * blockDim.y] = capUp;

    __syncthreads();

    // Example operation: write to output array
    if (x < width && y < height) {
        imgData[y * width + x] = sharedMem[sharedIndex];
        imgData[y * width + x + 1] = sharedMem[sharedIndex + blockDim.x * blockDim.y];
        imgData[y * width + x + width] = sharedMem[sharedIndex + 2 * blockDim.x * blockDim.y];
    }
}
