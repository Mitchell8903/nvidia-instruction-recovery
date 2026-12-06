// task: Batched Hamming window application for float frames
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define WINDOW_SIZE 512

extern "C" __global__ void kernel_entry(
    const float* __restrict__ input,
    float* __restrict__ output,
    const float* __restrict__ window,
    int frameCount,
    int frameSize)
{
    const int frameId = blockIdx.x * blockDim.x + threadIdx.x;
    if (frameId >= frameCount) return;

    const int offset = frameId * frameSize;
    for (int i = 0; i < frameSize; ++i)
    {
        const int idx = offset + i;
        if (idx >= frameSize) continue;

        output[idx] = input[idx] * window[i]; // Removed __syncthreads()
    }
}
