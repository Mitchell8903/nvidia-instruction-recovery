// task: Graph Laplacian matrix construction (float values)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float compute_laplacian_element(float* data_in, int node_index, int num_nodes, int feature_dim) {
    float laplacian = 0.0f;
    for (int i = 0; i < num_nodes; ++i) {
        if (node_index != i) {
            float dist = 0.0f;
            for (int j = 0; j < feature_dim; ++j) {
                dist += (data_in[node_index * feature_dim + j] - data_in[i * feature_dim + j]) * 
                       (data_in[node_index * feature_dim + j] - data_in[i * feature_dim + j]);
            }
            dist = sqrt(dist);
            if (dist > 0) {
                laplacian += data_in[i * feature_dim + feature_dim - 1] / dist;
            } else {
                laplacian += data_in[i * feature_dim + feature_dim - 1];
            }
        }
    }
    return laplacian;
}

extern "C" __global__ void kernel_entry(float* data_out, float* data_in, int num_nodes, int feature_dim) {
    int node_index = blockIdx.x;

    if (node_index >= num_nodes) {
        return;
    }

    extern __shared__ float shared_data[];

    shared_data[threadIdx.x] = compute_laplacian_element(data_in, node_index, num_nodes, feature_dim);
    __syncthreads();

    // Introduce WAW race by removing the guard and writing to the same address
    data_out[node_index * feature_dim + feature_dim - 1] = shared_data[0];
}
