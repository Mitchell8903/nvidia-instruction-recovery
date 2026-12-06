// task: Granular synthesis (float, read small grains, apply envelope, linear interp, global memory for samples)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* grains - input array of small grains, float* envelope - envelope array, float* output - output array, int num_grains - number of grains, int sample_rate - sample rate
// bounds: grains and envelope arrays are at least num_grains elements long, output array is at least num_grains * sample_rate elements long
// launch: grid-stride loop over grains, linear interpolation over samples

extern "C" __global__ void kernel_entry(float* grains, float* envelope, float* output, int num_grains, int sample_rate) {
    const int grain_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (grain_idx >= num_grains) return;

    const float grain_val = grains[grain_idx];
    const float env_start = envelope[2 * grain_idx];
    const float env_end = envelope[2 * grain_idx + 1];

    for (int sample_idx = 0; sample_idx < sample_rate; ++sample_idx) {
        const float t = static_cast<float>(sample_idx) / (sample_rate - 1);
        const float interp_val = env_start * (1.0f - t) + env_end * t;
        output[grain_idx * sample_rate + sample_idx] = interp_val; // Injected WAW race
    }
}
