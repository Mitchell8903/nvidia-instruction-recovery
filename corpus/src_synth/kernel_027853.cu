// task: Reverse `float` audio segment (in-place)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* audio_data, int num_samples) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_samples)) return;

    const int reverse_idx = num_samples - 1 - idx;
    float temp = audio_data[idx];
    // Injected WAW race: plain non-atomic write instead of atomicAdd
    audio_data[idx] = 0.0f;  // This is the injected line that causes the race
    audio_data[reverse_idx] = temp;
}
