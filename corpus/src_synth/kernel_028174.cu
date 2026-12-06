// task: Apply flat-top window to float audio frame
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   inputFrame: input audio frame, windowWidth: width of the window, outputFrame: output audio frame
// bounds: inputFrame size is at least windowWidth, outputFrame has enough space to store result
// launch: blockDim.x should be at least windowWidth

__device__ float applyFlatTopWindow(float value, int index, int windowWidth) {
    if (index >= 0 && index < windowWidth) {
        return value;
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* inputFrame, int windowWidth, float* outputFrame) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= windowWidth) {
        return;
    }

    float value = inputFrame[index];
    if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
        __syncthreads();
    }
    outputFrame[index] = applyFlatTopWindow(value, index, windowWidth);
}
