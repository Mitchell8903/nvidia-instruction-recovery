// task: Float 1D Windowing Function Application (Hamming)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: pointer to input array, size: number of elements in the array, windowSize: size of the Hamming window
// bounds: 0 <= size, 0 < windowSize <= size
// launch: grid-stride loop over the input array

__device__ float hammingWindow(int index, int windowSize) {
    return 0.54 - 0.46 * cos(2 * M_PI * index / (windowSize - 1));
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int size, int windowSize) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < size) {
        float sum = 0.0f;
        for (int i = -windowSize / 2; i <= windowSize / 2; ++i) {
            int winIdx = idx + i;
            if (winIdx >= 0 && winIdx < size) {
                sum += input[winIdx] * hammingWindow(i, windowSize);
            }
        }
        output[idx + 1] = sum;  // Out-of-bounds write
    }
}
