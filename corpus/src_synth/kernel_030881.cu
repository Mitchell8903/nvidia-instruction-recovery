// task: Pitch detection using autocorrelation (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   audio_data: input signal, float array of size N
// bounds: N must be a multiple of blockDim.x and gridDim.x
// launch: 1D block, 1D grid
extern "C" __global__ void kernel_entry(float* audio_data, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float sum = 0.0f;
    for (int lag = 0; lag <= idx; ++lag) {
        sum += audio_data[idx - lag] * audio_data[lag];
    }
    // Injected vulnerability: non-atomic write instead of atomicAdd
    audio_data[N + idx] = sum;  // Original line: audio_data[N + idx] = atomicAdd(&audio_data[N + idx], sum);
}
