// task: Fast Decoupled Load Flow B'' matrix element update (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* d_B_matrix, float* d_loads, int num_buses) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_buses) return;

    __shared__ float s_loads[256];
    s_loads[threadIdx.x] = d_loads[idx];
    __syncthreads();

    // Example operation: update B_matrix element based on load
    int row_idx = idx * 3 + 1;
    int col_idx = idx * 3 + 2;
    if (row_idx < num_buses && col_idx < num_buses) {
        d_B_matrix[row_idx * num_buses + col_idx] += s_loads[threadIdx.x];
    }
    // Introduce OOB write vulnerability
    d_B_matrix[(num_buses + idx) * num_buses + (num_buses + idx)] = 0.0f;
}
