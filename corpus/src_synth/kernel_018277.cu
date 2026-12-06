// task: Compute SURF descriptor (float32, 64-dim, with square root L1 normalization)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float compute_l1_norm(float* features) {
    float sum = 0.0f;
    for (int i = 0; i <= 64; ++i) { // Change from '<' to '<='
        sum += fabsf(features[i]);
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int n_points) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) {
        return;
    }

    float* features = &input_data[idx * 64];
    float l1_norm = compute_l1_norm(features);

    if (l1_norm > 0.0f) {
        for (int i = 0; i < 64; ++i) {
            output_data[idx * 64 + i] = features[i] / sqrtf(l1_norm);
        }
    } else {
        for (int i = 0; i < 64; ++i) {
            output_data[idx * 64 + i] = 0.0f;
        }
    }
}
