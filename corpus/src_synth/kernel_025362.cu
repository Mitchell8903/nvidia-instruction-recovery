// task: Traverse decision tree for batched samples (float features)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in_features - input features [batch_size, feature_count]
// bounds: batch_size > 0, feature_count > 0
// launch: grid stride loop over batch, shared memory for node pointers

extern "C" __global__ void kernel_entry(const float* __restrict__ in_features, int* out_predictions) {
    const int batch_size = blockDim.x * gridDim.x;
    const int feature_count = blockDim.y * gridDim.y;

    if (blockIdx.x >= gridDim.x || blockIdx.y >= gridDim.y)
        return;

    const int sample_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int feature_idx = blockIdx.y * blockDim.y + threadIdx.y;

    if (sample_idx >= batch_size || feature_idx >= feature_count)
        return;

    // Shared memory for node pointers
    __shared__ float shared_nodes[256]; // Adjust size as needed

    int current_node = 0; // Root node index
    while (current_node != -1) {
        const float feature_value = in_features[sample_idx * feature_count + feature_idx];
        if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
        if (feature_value < shared_nodes[current_node]) {
            current_node = static_cast<int>(shared_nodes[current_node + 256]);
        } else {
            current_node = static_cast<int>(shared_nodes[current_node + 257]);
        }
    }

    out_predictions[sample_idx] = current_node;
}
