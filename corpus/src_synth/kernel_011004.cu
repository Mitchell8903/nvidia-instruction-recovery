// task: Apply machine learning model for fraud scoring (int8, inference on quantized features)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data - input feature data, weights - model weights, scores - output scores
// bounds: data is [batch_size][feature_count], weights is [feature_count]
// launch: grid-stride loop over batch, shared memory for weights and intermediate results

extern "C" __global__ void kernel_entry(const int8_t* data, const float* weights, float* scores, int batch_size, int feature_count) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    extern __shared__ float s_weights[];
    float s_result = 0.0f;

    // Load weights into shared memory
    for (int f = threadIdx.x; f < feature_count; f += blockDim.x) {
        s_weights[f] = weights[f];
    }
    __syncthreads();

    // Compute score using grid-stride loop
    if (threadIdx.x % 2 == 0) { // Introduce divergence here
        for (long long f = idx * feature_count; f < (idx + 1) * feature_count; f++) {
            int feature_idx = f % feature_count;
            s_result += static_cast<float>(data[f]) * s_weights[feature_idx];
        }
    }

    // Write result back to global memory
    scores[idx] = s_result;
}
