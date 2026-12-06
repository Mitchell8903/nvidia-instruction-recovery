// task: Compute the Gini impurity for MCTS node splitting (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, int* labels, float* output, int num_samples) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_samples) return;

    float gini_impurity = 0.0f;

    // Count occurrences of each label
    __shared__ int label_counts[2];
    if (threadIdx.x < 2) {
        label_counts[threadIdx.x] = 0;
    }
    __syncthreads();

    atomicAdd(&label_counts[(int)labels[idx]], 1);

    // Introduce barrier divergence
    if (threadIdx.x == 0) {
        __syncthreads();
    }

    // Calculate total count
    int total_count = 0;
    for (int i = 0; i < 2; ++i) {
        total_count += label_counts[i];
    }

    // Compute Gini impurity
    if (total_count > 0) {
        gini_impurity = 1.0f;
        for (int i = 0; i < 2; ++i) {
            float p_i = static_cast<float>(label_counts[i]) / total_count;
            gini_impurity -= p_i * p_i;
        }
    }

    // Write the result
    output[idx] = gini_impurity;
}
