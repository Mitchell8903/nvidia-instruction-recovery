// task: Stack multiple tensors into a new dimension, float32.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int batchSize, int inputHeight, int inputWidth, int stackSize) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batchSize * inputHeight * inputWidth * stackSize) return;

    // Calculate the original indices
    int batch = idx / (inputHeight * inputWidth * stackSize);
    int height = (idx % (inputHeight * inputWidth * stackSize)) / (inputWidth * stackSize);
    int width = ((idx % (inputHeight * inputWidth * stackSize)) % (inputWidth * stackSize)) / stackSize;
    int channel = idx % stackSize;

    // Calculate the output index
    long long outputIdx = batch * inputHeight * inputWidth * stackSize + height * inputWidth * stackSize + width * stackSize + channel;

    // Copy the value to the output tensor with out-of-bounds read
    output[outputIdx] = input[idx + 1];  // Out-of-bounds read: shift index by +1
}
