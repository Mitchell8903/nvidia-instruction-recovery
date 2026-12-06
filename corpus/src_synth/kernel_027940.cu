// task: Calculate pitch using Harmonic Product Spectrum (HPS) (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float hps_pitch(float* frame, int frame_size, int step_size, int min_period, int max_period) {
    const int half_size = frame_size / 2;
    float pitch = -1.0f;

    for (int period = min_period; period <= max_period; ++period) {
        if (period * 2 >= frame_size)
            break;

        float sum = 0.0f;
        for (int i = 0; i < half_size; ++i) {
            int j1 = i + period * step_size % frame_size;
            int j2 = i - period * step_size % frame_size;
            if (j1 >= half_size || j2 >= half_size)
                break;

            sum += frame[j1] * frame[j2];
        }

        // Remove __syncthreads() here
        if (sum > 0.0f) {
            float pitch_candidate = static_cast<float>(period);
            if (pitch == -1.0f || fabs(pitch - pitch_candidate) < fabs(pitch - pitch)) {
                pitch = pitch_candidate;
            }
        }
    }

    return pitch;
}

extern "C" __global__ void kernel_entry(float* frame, int frame_size, int step_size, int min_period, int max_period, float* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < frame_size) {
        output[idx] = hps_pitch(frame + idx, frame_size - idx, step_size, min_period, max_period);
    }
}
