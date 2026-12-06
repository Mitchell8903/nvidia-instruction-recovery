// task: Float 1D Frequency Modulation (FM)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* output, float* input, int length, float frequency_deviation, float carrier_frequency, float sample_rate
// bounds: length > 0, frequency_deviation >= 0, carrier_frequency > 0, sample_rate > 0
// launch: grid-stride loop, each thread processes one element

__device__ float fm_sample(float time, float frequency_deviation, float carrier_frequency) {
    return sin(2 * M_PI * (carrier_frequency + frequency_deviation * sin(2 * M_PI * carrier_frequency * time)) * time);
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int length, float frequency_deviation, float carrier_frequency, float sample_rate) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= length) {  // out-of-bounds read here
        float time = static_cast<float>(index) / sample_rate;
        output[index] = fm_sample(time, frequency_deviation, carrier_frequency);
    }
}
