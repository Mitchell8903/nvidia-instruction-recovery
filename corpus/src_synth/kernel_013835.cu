// task: Float 1D Moving Average filter
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: float array of data, size: int number of elements in the array, windowSize: int size of the moving average window
// bounds: size > 0, windowSize > 1, windowSize <= size
// launch: gridDim.x * blockDim.x >= size
extern "C" __global__ void kernel_entry(float* input, float* output, int size, int windowSize) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float sum = 0.0f;
        for (int i = -windowSize / 2; i <= windowSize / 2; ++i) {
            long long j = idx + i;
            if (j >= 0 && j < size) {
                sum += input[j];
            }
        }
        output[idx] = sum / windowSize;
    }
}
