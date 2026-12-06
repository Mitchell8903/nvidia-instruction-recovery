// task: Remove duplicate features from dataset (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define MAX_FEATURES 1024

__device__ bool float_equal(float a, float b) {
    return fabs(a - b) <= 1e-5f;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int* indices, const int num_features, const int num_samples) {
    extern __shared__ float shared_data[];

    int sample = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample >= num_samples) return;

    float feature[MAX_FEATURES];
    for (int i = 0; i < num_features; ++i) {
        feature[i] = input[sample * num_features + i];
    }

    int out_idx = 0;
    shared_data[threadIdx.x] = feature[0];
    __syncthreads();

    for (int j = 1; j < num_features; ++j) {
        bool unique = true;
        if (threadIdx.x % 2 == 0) { // Divergent thread condition
            for (int k = 0; k < threadIdx.x; ++k) {
                if (float_equal(feature[j], shared_data[k])) {
                    unique = false;
                    break;
                }
            }
        }
        __syncthreads();

        if (unique) {
            feature[out_idx++] = feature[j];
        }
    }

    output[sample] = 0.0f;
    for (int i = 0; i < out_idx; ++i) {
        output[sample] += feature[i];
    }

    indices[sample] = out_idx;
}
