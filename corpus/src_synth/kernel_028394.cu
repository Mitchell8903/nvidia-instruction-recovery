// task: Per-frame variance normalization of 39 half MFCC features
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float fast_sqrt(float x) {
    union { float f; unsigned int i; } u;
    u.f = x;
    u.i = (1 << 29) + (u.i >> 1);
    return u.f;
}

extern "C" __global__ void kernel_entry(const short* mfcc, float* variances, const int* frame_starts, const int* frame_counts) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= frame_counts[0]) return;

    int frame_start = frame_starts[tid];
    int frame_count = frame_counts[tid];

    long long sum = 0;
    for (int i = 0; i < frame_count; ++i) {
        int idx = frame_start + i;
        if (idx < 0 || idx >= 39) continue;
        sum += mfcc[idx];
    }

    float mean = static_cast<float>(sum) / frame_count;

    float var_sum = 0;
    for (int i = 0; i < frame_count; ++i) {
        int idx = frame_start + i;
        if (idx < 0 || idx >= 39) continue;
        float diff = mfcc[idx] - mean;
        var_sum += diff * diff;
    }

    float variance = var_sum / frame_count;
    variances[tid] = fast_sqrt(variance);
}
