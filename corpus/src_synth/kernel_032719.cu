// task: Drug toxicity prediction (float, chemical feature based ML)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* features - input feature vectors for drugs, size = n_samples * n_features
// bounds: n_samples > 0, n_features > 0
// launch: at least one block with sufficient shared memory to hold the largest feature vector

__device__ float dotProduct(float* a, float* b, int size) {
    __shared__ float s_a[256];
    __shared__ float s_b[256];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;

    if (i < size) {
        s_a[tid] = a[i];
        s_b[tid] = b[i];
    } else {
        s_a[tid] = 0.0f;
        s_b[tid] = 0.0f;
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sum += s_a[tid] * s_b[tid + s];
        }
        __syncthreads();
    }

    return sum;
}

extern "C" __global__ void kernel_entry(float* features, float* predictions, int n_samples, int n_features) {
    int sample_id = blockIdx.x * blockDim.x + threadIdx.x;

    if (sample_id >= n_samples) {
        return;
    }

    float prediction = 0.0f;
    for (int feature_id = 0; feature_id < n_features; ++feature_id) {
        int feature_offset = sample_id * n_features + feature_id;
        // Remove the __syncthreads() to introduce a WAW race
        predictions[sample_id] += dotProduct(&features[feature_offset], &features[feature_offset], n_features);
    }
}
