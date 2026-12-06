// task: Direct convolution backward pass (input gradient), float
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* inputGrad, const float* weight, const float* outputGrad, int* spatialIndex, int inputChannels, int filterChannels, int spatialSize, int batchSize) {
    int batch = blockIdx.x * blockDim.x + threadIdx.x;
    if (batch >= batchSize) return;

    __shared__ float sharedInput[16][16];
    __shared__ float sharedWeight[3][3];

    int outputIndex = spatialIndex[batch] * inputChannels;
    for (int c = 0; c < filterChannels; ++c) {
        int weightOffset = c * spatialSize * spatialSize + (spatialIndex[batch] * spatialSize + threadIdx.y) * spatialSize + threadIdx.x;
        sharedWeight[threadIdx.y][threadIdx.x] = weight[weightOffset];

        // Removed __syncthreads() here to introduce a race
        for (int ic = 0; ic < inputChannels; ++ic) {
            float sum = 0.0f;
            int inputOffset = batch * inputChannels * spatialSize * spatialSize + ic * spatialSize * spatialSize + (spatialIndex[batch] * spatialSize + threadIdx.y) * spatialSize + threadIdx.x;
            for (int ky = -1; ky <= 1; ++ky) {
                for (int kx = -1; kx <= 1; ++kx) {
                    int inputX = threadIdx.x + kx, inputY = threadIdx.y + ky;
                    if (inputX >= 0 && inputX < spatialSize && inputY >= 0 && inputY < spatialSize) {
                        sum += sharedInput[inputY][inputX] * sharedWeight[1 + ky][1 + kx];
                    }
                }
            }

            int inputGradOffset = batch * inputChannels * spatialSize * spatialSize + ic * spatialSize * spatialSize + (spatialIndex[batch] * spatialSize + threadIdx.y) * spatialSize + threadIdx.x;
            atomicAdd(&inputGrad[inputGradOffset], sum);
        }
    }
}
