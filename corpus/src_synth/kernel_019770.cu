// task: Compute descriptor for an image patch using deep learning features (float, pre-trained network inference).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   patchData - input patch data, height x width float array
//         patchWidth- width of the patch in pixels
//         patchHeight - height of the patch in pixels
//         weights     - pre-trained network weights, 3D float array (output channels x input channels x kernel size)
//         bias        - pre-trained network bias, 1D float array (output channels)
// bounds: patchWidth and patchHeight are positive integers up to 256, weights dimensions match the network architecture
// launch: gridDim.x = ceil(patchWidth / blockDim.x), gridDim.y = ceil(patchHeight / blockDim.y), blockDim.x * blockDim.y >= patchWidth * patchHeight

extern "C" __global__ void kernel_entry(float* patchData, float* descriptor, int patchWidth, int patchHeight, float* weights, float* bias) {
    const int outputChannels = 128; // Example number of output channels
    const int kernelSize = 3;       // Example kernel size

    __shared__ float sharedPatch[outputChannels * kernelSize * kernelSize];
    __shared__ float sharedWeights[outputChannels * kernelSize * kernelSize];

    int xIndex = blockIdx.x * blockDim.x + threadIdx.x;
    int yIndex = blockIdx.y * blockDim.y + threadIdx.y;

    if (xIndex < patchWidth && yIndex < patchHeight) {
        int linearIndex = yIndex * patchWidth + xIndex;
        for (int c = 0; c < outputChannels; ++c) {
            float sum = bias[c];
            for (int ky = -kernelSize / 2; ky <= kernelSize / 2; ++ky) {
                for (int kx = -kernelSize / 2; kx <= kernelSize / 2; ++kx) {
                    int patchX = xIndex + kx;
                    int patchY = yIndex + ky;
                    if (patchX >= 0 && patchX < patchWidth && patchY >= 0 && patchY < patchHeight) {
                        int patchLinearIndex = patchY * patchWidth + patchX;
                        sum += patchData[linearIndex * outputChannels + c] * weights[c * kernelSize * kernelSize + (ky * kernelSize + kx)];
                    }
                }
            }
            sharedPatch[c * kernelSize * kernelSize + linearIndex % (kernelSize * kernelSize)] = sum;
        }
    }

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        for (int c = 0; c < outputChannels; ++c) {
            descriptor[blockIdx.x * blockDim.x + blockIdx.y] += sharedPatch[c * kernelSize * kernelSize];
        }
    }
}
