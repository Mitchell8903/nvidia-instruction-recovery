// task: SART backprojection, float, accumulating with pixel-wise confidence weighting
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   inputImage [input image data], weights [confidence weights for each pixel], outputProjection [output projection data]
// bounds: inputImage has dimensions width x height, weights has same dimensions as inputImage, outputProjection has dimensions width x numViews
// launch: blockIdx.x and blockIdx.y index the pixel in inputImage and weights, blockDim.x is the number of views to process per block

extern "C" __global__ void kernel_entry(float* inputImage, float* weights, float* outputProjection, int width, int height, int numViews) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float sharedInput[256];
    __shared__ float sharedWeights[256];

    const int sharedIndex = threadIdx.x;
    sharedInput[sharedIndex] = inputImage[y * width + x];
    sharedWeights[sharedIndex] = weights[y * width + x];
    
    for (int view = 0; view < numViews; ++view) {
        const float inputValue = sharedInput[threadIdx.x];
        const float weightValue = sharedWeights[threadIdx.x];
        // Perform SART backprojection here
        // Example operation:
        outputProjection[y * numViews + view] += inputValue * weightValue;
    }
}
