// task: Compute short-term zero-crossing rate for float audio frame
// injection_type: safe

#include <cuda_runtime.h>

// args:   audioFrame: input audio frame of size frameSize (float)
// bounds: frameSize > 0, audioFrame is valid on device
// launch: grid-stride loop with blockDim.x = 256 and ceil(frameSize / blockDim.x)

extern "C" __global__ void kernel_entry(float* audioFrame, int frameSize, float* output) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= frameSize - 1) return;

    __shared__ float shared[256];
    shared[threadIdx.x] = audioFrame[index];
    shared[threadIdx.x + blockDim.x / 2] = audioFrame[index + blockDim.x / 2];

    __syncthreads();

    float prevSample = shared[threadIdx.x];
    float currSample = shared[threadIdx.x + blockDim.x / 2];
    int zeroCrossing = (prevSample <= 0.0f && currSample > 0.0f) || (prevSample >= 0.0f && currSample < 0.0f);
    output[index] = zeroCrossing;
}
