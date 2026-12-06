// task: Batched VAD using GMM posteriors with texture memory GMM parameters (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* gmm_params, int32_t num_states, int32_t num_features, float* posteriors, float* vad_output, int32_t batch_size, int32_t seq_len
// bounds: 0 <= state < num_states, 0 <= feature < num_features, 0 <= b < batch_size, 0 <= t < seq_len
// launch: (num_features + blockDim.x - 1) / blockDim.x, 1, 1

extern "C" __global__ void kernel_entry(float* gmm_params, int32_t num_states, int32_t num_features, float* posteriors, float* vad_output, int32_t batch_size, int32_t seq_len) {
    const int feature = blockIdx.x * blockDim.x + threadIdx.x;
    if (feature >= num_features) return;

    for (int b = 0; b < batch_size; ++b) {
        for (int t = 0; t < seq_len; ++t) {
            float max_posterior = -1.0f;
            for (int state = 0; state < num_states; ++state) {
                float posterior = posteriors[b * seq_len * num_features + t * num_features + feature];
                if (posterior > max_posterior) {
                    max_posterior = posterior;
                }
            }
            vad_output[b * seq_len * num_features + t * num_features + feature] = max_posterior;
        }
    }
}
