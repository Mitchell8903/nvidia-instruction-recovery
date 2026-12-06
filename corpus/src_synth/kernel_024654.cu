// task: Compute correlation matrix for float feature data.
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data - pointer to feature data (float), n_samples - number of samples, n_features - number of features
// bounds: n_samples > 0, n_features > 0, input_data is at least n_samples * n_features * sizeof(float) bytes
// launch: <n_blocks x 1>, grid stride loop, each thread computes a correlation value

__device__ float dot_product(const float* data1, const float* data2, int len) {
    float sum = 0.0f;
    for (int i = 0; i < len; ++i) {
        sum += data1[i] * data2[i];
    }
    return sum;
}

__device__ float norm(const float* data, int len) {
    float sum = 0.0f;
    for (int i = 0; i < len; ++i) {
        sum += data[i] * data[i];
    }
    return sqrt(sum);
}

extern "C" __global__ void kernel_entry(float* output, const float* input_data, int n_samples, int n_features) {
    int feature1 = blockIdx.x;
    int feature2 = threadIdx.x;

    if (feature1 >= n_features || feature2 >= n_features) return;

    float mean1 = 0.0f, mean2 = 0.0f, numerator = 0.0f, denominator1 = 0.0f, denominator2 = 0.0f;
    
    for (int sample = 0; sample < n_samples; ++sample) {
        int index1 = sample * n_features + feature1;
        int index2 = sample * n_features + feature2;

        mean1 += input_data[index1];
        mean2 += input_data[index2];
    }

    mean1 /= n_samples;
    mean2 /= n_samples;

    for (int sample = 0; sample < n_samples; ++sample) {
        int index1 = sample * n_features + feature1;
        int index2 = sample * n_features + feature2;

        float diff1 = input_data[index1] - mean1;
        float diff2 = input_data[index2] - mean2;

        numerator += diff1 * diff2;
        denominator1 += diff1 * diff1;
        denominator2 += diff2 * diff2;
    }

    if (denominator1 == 0.0f || denominator2 == 0.0f) {
        output[feature1 * n_features + feature2] = 0.0f;
    } else {
        output[feature1 * n_features + feature2] = numerator / (sqrt(denominator1) * sqrt(denominator2));
    }
}
