// task: Multi-tap delay line update for acoustic effects (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_signal[] : input audio signal, float array
// bounds: grid size must be equal to the number of channels, block size must be 1
// launch: each thread updates one channel's delay line

__device__ void update_delay_line(float* delay_line, const float* input_signal, int length, int delay) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < length) {
        delay_line[idx] = input_signal[idx];
    }
}

extern "C" __global__ void kernel_entry(float* output, const float* input_signal, int length, int delay) {
    __shared__ float shared_delay_line[256];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < length) {
        shared_delay_line[(threadIdx.x + delay) % 256] = input_signal[idx]; // Swap read and write
        output[idx] = shared_delay_line[threadIdx.x];
    }
}
