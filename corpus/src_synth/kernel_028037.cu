// task: Sawtooth wave generation (float, band-limited, per-sample)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float *output, int samples, float frequency, float sample_rate
// bounds: samples > 0, frequency >= 0, sample_rate > 0
// launch: grid stride loop over samples

__device__ float sawtooth(float t) {
    return fmod(t, 1.0f);
}

extern "C" __global__ void kernel_entry(float *output, int samples, float frequency, float sample_rate) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < samples) {
        float t = static_cast<float>(idx) / sample_rate;
        output[idx] = sawtooth(frequency * t);
    }
}
