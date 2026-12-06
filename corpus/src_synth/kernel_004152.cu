// task: Build int degree array from CSR graph
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data_ptr: pointer to the CSR row indices array (int)
// bounds: data_ptr is at least n+1 elements long where n is the number of nodes
// launch: grid size: (num_nodes + blockDim.x - 1) / blockDim.x, block size: any

__device__ int compute_degree(int i, const int* data_ptr) {
    return data_ptr[i + 1] - data_ptr[i];
}

extern "C" __global__ void kernel_entry(const int* data_ptr, int* degree_array, int num_nodes) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_nodes) {
        degree_array[idx] = compute_degree(idx, data_ptr);
    }
}
