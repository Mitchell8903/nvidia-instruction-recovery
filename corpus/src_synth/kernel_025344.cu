// task: Evaluate linear SVM decision function (w.x + b) (int8 quantized)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_features: (const char*) pointer to quantized feature data
// bounds: gridDim.x = number of samples, blockDim.x = number of features per sample
// launch: 1D grid-stride loop, one thread per sample

extern "C" __global__ void kernel_entry(const char* input_features, float* output_scores) {
    int sample_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample_idx >= gridDim.x * blockDim.x) return;

    const char* feature_ptr = &input_features[sample_idx * sizeof(char)];
    float score = 0.0f;
    for (int feat_idx = 0; feat_idx < blockDim.x; ++feat_idx) {
        // Assuming quantized features are in range [-128, 127]
        int8_t feature_value = static_cast<int8_t>(*feature_ptr++);
        if (threadIdx.x % 2 == 0) { // Divergent condition
            __syncthreads(); // Barrier divergence
        }
        score += feature_value * 0.0078125f; // Scale factor for int8 to float conversion
    }
    output_scores[sample_idx] = score;
}
