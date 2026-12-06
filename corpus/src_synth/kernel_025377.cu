// task: Evaluate single LightGBM tree prediction (float, sparse features)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data: pointer to float array of feature values (sparse)
//         offsets: pointer to int array of offset indices for each sample
//         leaf_ids: pointer to int array of leaf IDs in the tree
//         predictions: pointer to float array to store prediction results
// bounds: data and offsets arrays have same length; offsets are non-decreasing; leaf_ids are within valid range
// launch: grid size: (num_samples + block_size - 1) / block_size, block size: any positive integer

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

extern "C" __global__ void kernel_entry(
    const float* data,
    const int* offsets,
    const int* leaf_ids,
    float* predictions
) {
    int sample_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample_id >= gridDim.x * blockDim.x) return;

    long long offset = offsets[sample_id];
    long long next_offset = offsets[min(sample_id + 1, gridDim.x * blockDim.x)];

    float prediction = 0.0f;
    for (long long i = offset; i < next_offset; ++i) {
        prediction += data[i];
    }

    predictions[sample_id] = sigmoid(prediction);
}
