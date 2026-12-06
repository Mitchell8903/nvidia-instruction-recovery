// task: Copy neural network weights from one evolved network to another.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src_weights [pointer to source weights], dst_weights [pointer to destination weights], num_weights [number of weights]
// bounds: src_weights and dst_weights must be valid pointers; num_weights > 0
// launch: gridDim.x * blockDim.x >= num_weights

extern "C" __global__ void kernel_entry(char* src_weights, char* dst_weights, int num_weights) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_weights) {
        // Removed the synchronization barrier
        dst_weights[idx] = src_weights[idx];
    }
}
