// task: Apply Hanning window to half audio frame in-place
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   audio_frame: input/output audio frame of length N
// bounds: N is a power of 2, at least 16
// launch: (N/32) x 32

__device__ float hanning_window(long long i, long long N) {
    return 0.5 * (1 - cos(2 * M_PI * i / (N - 1)));
}

extern "C" __global__ void kernel_entry(float* audio_frame, long long N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N / 2) return;

    float val = audio_frame[idx];
    audio_frame[idx] *= hanning_window(idx, N);
}
