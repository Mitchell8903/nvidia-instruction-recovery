// task: Add int8 edge attribute to existing CSR representation
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* csr_values, int* csr_indices, int* csr_indptr, char* new_edge_attr, int num_nodes, int num_edges) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_nodes) return;

    for (int i = csr_indptr[row]; i < csr_indptr[row + 1]; ++i) {
        int col = csr_indices[i];
        char value = new_edge_attr[i];

        // Bounds check
        if (col >= 0 && col < num_nodes) {
            long long index = row * static_cast<long long>(num_nodes) + col;
            csr_values[index] = value; // Race condition here due to missing __syncthreads()
        }
    }

    __syncthreads();
}
