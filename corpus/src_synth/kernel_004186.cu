// task: GNN feature transformation for int8 features
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ int8_t apply_activation(int8_t feature) {
    // Example activation function: simple thresholding
    return (feature > 127) ? 1 : -1;
}

extern "C" __global__ void kernel_entry(int8_t* input_features, int8_t* output_features, int num_nodes, int features_per_node) {
    long long node = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (node >= num_nodes) return;

    for (int feature = 0; feature < features_per_node; ++feature) {
        long long index = node * features_per_node + feature;
        output_features[index] = apply_activation(input_features[index]); // Remove atomic guard
    }
}
