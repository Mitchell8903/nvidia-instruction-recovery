// task: Graph convolutional network feature aggregation (float features)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* row_ptr, int* col_idx, float* features, float* output, int num_nodes) {
    __shared__ float shared_features[256];

    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= num_nodes) return;

    float sum = 0.0f;
    for (int i = row_ptr[node]; i < row_ptr[node + 1]; ++i) {
        int neighbor = col_idx[i];
        if (neighbor >= 0 && neighbor < num_nodes) {
            shared_features[threadIdx.x] = features[neighbor * blockDim.x + threadIdx.x];
            // Removed the __syncthreads() here

            sum += shared_features[threadIdx.x];
            __syncthreads();
        }
    }

    output[node * blockDim.x + threadIdx.x] = sum;
}
