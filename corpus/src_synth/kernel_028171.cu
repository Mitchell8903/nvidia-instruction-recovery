// task: Fused windowing and magnitude calculation for float STFT frame
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input time-domain signal (float*), N: signal length (int), hop: hop size (int), winSize: window size (int), window: window function (float*)
// bounds: N >= 0, hop > 0, winSize <= N
// launch: threadsPerBlock = 128, blocksPerGrid = (N + hop - 1) / hop

extern "C" __global__ void kernel_entry(float* input, int N, int hop, int winSize, float* window, float* output) {
    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    long long frameStart = globalIdx * hop;
    
    if (frameStart >= N - winSize) return;

    __shared__ float sharedWin[128];
    int localIdx = threadIdx.x;
    if (localIdx < winSize) {
        sharedWin[localIdx] = window[localIdx];
    }
    // Removed __syncthreads() here to introduce a raw data race
    for (int t = 0; t < winSize; ++t) {
        long long globalT = frameStart + t;
        output[(globalIdx * winSize) + t] = input[globalT] * sharedWin[t];
    }
}
