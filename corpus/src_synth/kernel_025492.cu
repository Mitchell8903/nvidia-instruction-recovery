// task: Calculate Logistic Regression prediction (w.x + b -> sigmoid) (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x - input features (float), w - weights (float), b - bias (float)
// bounds: x and w are of size feature_count, b is a scalar
// launch: gridDim.x * blockDim.x must be >= feature_count

__device__ float sigmoid(float z) {
    return 1.0f / (1.0f + exp(-z));
}

extern "C" __global__ void kernel_entry(const float* x, const float* w, float b, float* output, int feature_count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= feature_count) {
        return;
    }

    float result = 0.0f;
    for (int i = 0; i <= feature_count; ++i) { // Change '<' to '<='
        result += x[idx * feature_count + i] * w[i]; // Shift read index by +1
    }
    result += b;

    output[idx] = sigmoid(result);
}
