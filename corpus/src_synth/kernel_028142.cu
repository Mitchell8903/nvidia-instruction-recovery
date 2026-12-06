// task: Apply Hamming window to half audio frame out-of-place
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   audioFrame: input audio frame (float), N: size of the audio frame (int), hammingWindow: pre-computed Hamming window coefficients (float), outputFrame: output audio frame (float)
// bounds: N is a power of 2, audioFrame and outputFrame are at least N elements long
// launch: gridDim.x * blockDim.x >= N / 2

__device__ __forceinline__ float hammingWindowFunction(int n, int N) {
    return 0.54 - 0.46 * cos(2 * M_PI * n / (N - 1));
}

extern "C" __global__ void kernel_entry(float* audioFrame, int N, const float* hammingWindow, float* outputFrame) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N / 2) {
        outputFrame[idx] = audioFrame[idx]; // Removed the write-after-write
    }
}
