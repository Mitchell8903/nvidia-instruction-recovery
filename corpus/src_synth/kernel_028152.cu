// task: Apply Bartlett window to float audio frame
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input audio frame (float), output: output audio frame (float), N: size of the frame
// bounds: N > 0
// launch: gridDim.x * blockDim.x >= N, to ensure all elements are processed

extern "C" __global__ void kernel_entry(float* input, float* output, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        output[idx] = input[idx] * ((2.0f / (N - 1)) * idx - 1.0f);
    }
}
