// task: Tensor element-wise bitwise left circular shift (int)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   inputTensor: pointer to input tensor elements, outputTensor: pointer to output tensor elements, numElements: number of elements in the tensor
// bounds: numElements is non-negative
// launch: gridDim.x * blockDim.x >= numElements

__device__ int leftCircularShift(int value, int shift) {
    return (value << shift) | (value >> (32 - shift));
}

extern "C" __global__ void kernel_entry(int* inputTensor, int* outputTensor, int numElements) {
    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (globalIdx < numElements) {
        int value = inputTensor[globalIdx];
        outputTensor[globalIdx] = leftCircularShift(value, globalIdx % 32); // Removed __syncthreads()
    }
}
