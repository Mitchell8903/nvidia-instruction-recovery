// task: Compact an array of illegal faces into a dense list (float indices)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* inputFaces - pointer to input array of illegal faces
//         int  inputCount  - number of elements in inputFaces
//         float* outputFaces - pointer to output array for compacted faces
//         int  maxOutputCount - maximum number of elements that can be written to outputFaces
// bounds: inputCount >= 0, maxOutputCount > 0, outputFaces must have at least maxOutputCount * sizeof(float)
// launch: grid-stride loop with blockDim.x = 256, blockIdx.x < (maxOutputCount + blockDim.x - 1) / blockDim.x

__device__ void clamp(float& value) {
    if (value < 0.0f) value = 0.0f;
    else if (value > 1.0f) value = 1.0f;
}

extern "C" __global__ void kernel_entry(const float* inputFaces, int inputCount, float* outputFaces, int maxOutputCount) {
    long long globalIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIndex >= maxOutputCount) return;

    float faceValue = inputFaces[globalIndex];
    clamp(faceValue);

    outputFaces[globalIndex] = faceValue;
}
