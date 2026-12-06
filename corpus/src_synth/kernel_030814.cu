// task: Beamforming broadband signal processing (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* input_signal,
    float* weights,
    float* output_buffer,
    int num_samples,
    int num_beams)
{
    const long long sample_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample_idx >= num_samples) return;

    float sum = 0.0f;
    for (int beam_idx = 0; beam_idx < num_beams; ++beam_idx) {
        long long weight_idx = beam_idx * num_samples + sample_idx;
        if (weight_idx >= num_samples * num_beams) break;
        sum += input_signal[weight_idx] * weights[beam_idx];
    }

    // Introduce WAR data race by removing __syncthreads()
    output_buffer[sample_idx] = sum;  // Write before read
}
