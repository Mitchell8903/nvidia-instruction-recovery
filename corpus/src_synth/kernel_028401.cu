// task: Fused MFCC, Delta, Delta-Delta, and mean-variance normalization (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data - input audio data as float array
//         output_data - output feature data as float array
// bounds: input_data size is at least 1024, output_data size is at least 384
// launch: gridDim.x * blockDim.x should be >= input_data_size / 64

__device__ float clip(float value) {
    return fmaxf(fminf(value, 3.402823466e+38F), -3.402823466e+38F);
}

__device__ float mean(const float* data, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += data[i];
    }
    return sum / static_cast<float>(size);
}

__device__ float variance(const float* data, int size, float mean_value) {
    float var = 0.0f;
    for (int i = 0; i < size; ++i) {
        var += (data[i] - mean_value) * (data[i] - mean_value);
    }
    return var / static_cast<float>(size);
}

extern "C" __global__ void kernel_entry(const float* input_data, float* output_data, int num_frames, int frame_length) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_frames * frame_length) return;

    const int frame_idx = idx / frame_length;
    const int sample_idx = idx % frame_length;

    // Extract MFCC features
    float mfcc[13];
    for (int i = 0; i < 13; ++i) {
        int bin_index = i * frame_length + sample_idx;
        if (bin_index >= num_frames * frame_length) continue;
        mfcc[i] = clip(input_data[bin_index]);
    }

    // Compute Delta and Delta-Delta
    float delta[13];
    float dd_delta[13];
    for (int i = 0; i < 13; ++i) {
        if (sample_idx == 0) {
            delta[i] = clip(mfcc[i]);
            dd_delta[i] = clip(mfcc[i]);
        } else if (sample_idx == frame_length - 1) {
            delta[i] = clip((mfcc[i] + mfcc[i - 1]) / 2.0f);
            dd_delta[i] = clip((mfcc[i] + mfcc[i - 1]) / 4.0f);
        } else {
            delta[i] = clip((mfcc[i + 1] - mfcc[i - 1]) * 0.5f);
            dd_delta[i] = clip((mfcc[i + 2] - 2.0f * mfcc[i + 1] + mfcc[i]) * 0.25f);
        }
    }

    // Normalize features
    float mean_mfcc = mean(mfcc, 13);
    float variance_mfcc = variance(mfcc, 13, mean_mfcc);

    float mean_delta = mean(delta, 13);
    float variance_delta = variance(delta, 13, mean_delta);

    float mean_dd_delta = mean(dd_delta, 13);
    float variance_dd_delta = variance(dd_delta, 13, mean_dd_delta);

    // Store results
    for (int i = 0; i < 13; ++i) {
        output_data[frame_idx * 42 + i] = clip((mfcc[i] - mean_mfcc) / sqrtf(variance_mfcc));
        output_data[frame_idx * 42 + 13 + i] = clip((delta[i] - mean_delta) / sqrtf(variance_delta));
        output_data[frame_idx * 42 + 26 + i] = clip((dd_delta[i] - mean_dd_delta) / sqrtf(variance_dd_delta));
    }
}
