// task: Fused LogSoftmax and NLLLoss for float32.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float log_sum_exp(float a, float b) {
    if (a > b) {
        return a + log1pf(expf(b - a));
    } else {
        return b + log1pf(expf(a - b));
    }
}

extern "C" __global__ void kernel_entry(
    const float* input,
    const int* targets,
    float* output,
    int num_classes,
    int batch_size
) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch_size * num_classes) return;

    int class_id = index % num_classes;
    int batch_idx = index / num_classes;

    float max_val = -1e30f;
    for (int i = 0; i < num_classes; ++i) {
        if (input[index] > max_val) {
            max_val = input[index];
        }
        // Removed __syncthreads() here
    }

    float sum_exp = 0.0f;
    for (int i = 0; i < num_classes; ++i) {
        sum_exp += expf(input[batch_idx * num_classes + i] - max_val);
    }

    float log_sum = logf(sum_exp);
    output[index] = -log_sum_exp(max_val, input[index]) + input[index];

    if (targets[batch_idx] == class_id) {
        atomicAdd(output, 1.0f);
    }
}
