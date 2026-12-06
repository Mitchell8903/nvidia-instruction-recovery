// task: Layer Normalization (mean and var computed per layer feature), float32.
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data: pointer to input data, shape [batch_size, features]
// bounds: input_data is non-null, batch_size > 0, features > 0
// launch: one block per feature, threads per block >= batch_size

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int batch_size, int features) {
    const int tid = threadIdx.x;
    const int feature_id = blockIdx.x;

    if (feature_id < features) {
        float sum = 0.0f;
        float sum_squares = 0.0f;

        // Compute mean and variance
        for (int i = tid; i < batch_size; i += blockDim.x) {
            const int index = feature_id * batch_size + i;
            sum += input_data[index];
            sum_squares += input_data[index] * input_data[index];
        }
        __syncthreads();

        float mean = 0.0f;
        float variance = 0.0f;

        if (tid == 0) {
            mean = sum / batch_size;
            variance = (sum_squares / batch_size) - (mean * mean);
        }
        __syncthreads();

        // Normalize
        for (int i = tid; i < batch_size; i += blockDim.x) {
            const int index = feature_id * batch_size + i;
            output_data[index] = (input_data[index] - mean) / sqrtf(variance + 1e-5f);
        }
    }
}
