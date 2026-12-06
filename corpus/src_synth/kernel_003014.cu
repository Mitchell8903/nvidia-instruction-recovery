// task: Compute BSDF values for a layered material (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* bsdf_values, const float* input_data, int num_layers) {
    int layer = blockIdx.x * blockDim.x + threadIdx.x;
    if (layer >= num_layers) return;

    // Initialize shared memory
    extern __shared__ float shared_layer_data[];
    int shared_idx = threadIdx.x;
    shared_layer_data[shared_idx] = input_data[layer];
    // Removed the synchronization barrier

    // Perform BSDF computation using the shared data
    float bsdf_value = 0.0f;
    for (int i = shared_idx; i < shared_idx + blockDim.x && i < num_layers; ++i) {
        bsdf_value += shared_layer_data[i];
    }

    // Write result to global memory
    bsdf_values[layer] = bsdf_value;
}
