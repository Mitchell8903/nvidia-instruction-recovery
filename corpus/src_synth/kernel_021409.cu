// task: Update float bat loudness and pulse rate based on successful global search
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void update_loudness_and_pulse_rate(float *bat_loudness, float *bat_pulse_rate, int *global_search_result) {
    int bat_id = threadIdx.x + blockIdx.x * blockDim.x;
    if (bat_id >= blockDim.x * gridDim.x) return;

    // Bounds check for global search result
    if (global_search_result[bat_id] != -1) {
        float loudness_boost = 0.1f * global_search_result[bat_id];
        float pulse_rate_increase = 5.0f * global_search_result[bat_id];

        bat_loudness[bat_id] = loudness_boost; // Remove atomicAdd
        bat_pulse_rate[bat_id] = pulse_rate_increase; // Remove atomicAdd
    }
}

extern "C" __global__ void kernel_entry(float *bat_loudness, float *bat_pulse_rate, int *global_search_result) {
    update_loudness_and_pulse_rate(bat_loudness, bat_pulse_rate, global_search_result);
}
