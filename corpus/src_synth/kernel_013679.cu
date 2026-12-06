// task: SPECT count rate correction, float, dead time model application
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* counts, float* rates, float* dt_model, int n_channels, int n_times) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const long long global_index = static_cast<long long>(bid) * blockDim.x + tid;

    if (global_index >= static_cast<long long>(n_channels) * n_times) return;

    const int channel = global_index / n_times;
    const int time_bin = global_index % n_times;

    float count_rate = counts[global_index]; // Race condition here
    __syncthreads(); // Missing synchronization barrier

    float dt_factor = dt_model[channel];

    rates[global_index] = count_rate * dt_factor;
}
