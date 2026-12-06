// task: Apply custom 1D separable filter to float image (vertical pass)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   imageWidth: width of the input image in pixels
// bounds: imageWidth > 0, imageHeight > 0
// launch: 1D block size of (blockSizeX), grid size of ((imageWidth + blockSizeX - 1) / blockSizeX)
extern "C" __global__ void kernel_entry(float* inputImage, float* outputImage, float* filter, int filterSize, int imageWidth, int imageHeight) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= imageWidth) return;

    float sum = 0.0f;
    for (int j = 0; j < filterSize; ++j) {
        int y = idx - j + filterSize / 2;
        if (y >= 0 && y < imageWidth) {
            sum += inputImage[y * imageHeight + threadIdx.x] * filter[j];
        }
    }

    // Remove the syncthreads here
    // __syncthreads();

    outputImage[idx * imageHeight + threadIdx.x] = sum;
}
