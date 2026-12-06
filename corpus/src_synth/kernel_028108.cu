// task: Speech enhancement using a deep learning model (inference only, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   inData - input audio data, outData - output audio data, filterSize - size of the convolutional kernel, stride - stride of the convolutional kernel
// bounds: inData and outData are at least as large as needed for the given size and stride; filterSize is positive; stride is positive and less than or equal to filterSize
// launch: grid size must be at least (outSize + blockDim.x - 1) / blockDim.x, where outSize = (size - filterSize + stride) / stride

extern "C" __global__ void kernel_entry(float* inData, float* outData, int size, float* filter, int filterSize, int stride) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= size) return;

    float result = 0.0f;
    for (int i = 0; i < filterSize; ++i) {
        int inIndex = index - i * stride;
        if (inIndex >= 0 && inIndex < size) {
            result += inData[inIndex] * filter[i];
        }
    }

    // Removed __syncthreads()
    outData[index] = result;
}
