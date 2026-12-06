// task: Real-time pitch shifter - post-synthesis frame overlap-add (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input signal array, out: output signal array, n: number of frames, frameSize: size of each frame, hopSize: hop size between frames
// bounds: 0 <= in[i][j] <= 1.0, 0 <= j < n*frameSize
// launch: gridDim.x = (n * frameSize + blockDim.x - 1) / blockDim.x, blockDim.x >= frameSize

extern "C" __global__ void kernel_entry(float* in, float* out, int n, int frameSize, int hopSize) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n * frameSize) {
        int frameIdx = idx / frameSize;
        int offset = idx % frameSize;
        for (int i = 0; i < frameSize; ++i) {
            out[idx + i] = in[(frameIdx * hopSize + offset + i + frameSize) % (n * frameSize)];
        }
    }
}
