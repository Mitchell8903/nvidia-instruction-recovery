// task: In-place pre-emphasis filter for half audio frame
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   audioFrame: input and output audio frame (float*), size: number of samples in the frame (int)
// bounds: 0 <= size <= 16384
// launch: at least one block with threads equal to or greater than size

__device__ float preEmphasis(float prev, float current) {
    return current - 0.97f * prev;
}

extern "C" __global__ void kernel_entry(float* audioFrame, int size) {
    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;

    if (globalIdx >= size) {
        return;
    }

    float prev = (globalIdx > 0) ? audioFrame[globalIdx - 1] : 0.0f;
    audioFrame[globalIdx] = preEmphasis(prev, audioFrame[globalIdx + 1]); // OOB read
}
