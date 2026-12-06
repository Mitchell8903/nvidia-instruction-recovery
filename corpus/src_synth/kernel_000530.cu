// task: COO SpMV for float using warp-level atomic adds on output vector
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_coo_indices_i: row indices of the COO matrix, in_coo_indices_j: column indices of the COO matrix, in_coo_values: non-zero values of the COO matrix, out_vector: output vector to be updated, n_rows: number of rows in the matrix
// bounds: 0 <= i < n_rows for all elements in in_coo_indices_i
// launch: gridDim.x * blockDim.x >= max(in_coo_indices_i)
extern "C" __global__ void kernel_entry(int* in_coo_indices_i, int* in_coo_indices_j, float* in_coo_values, float* out_vector, int n_rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows) return;

    volatile float temp_sum = 0.0f;
    for (int j = 0; j < gridDim.x * blockDim.x; ++j) {
        if (in_coo_indices_i[j] == i) {
            temp_sum += __ldg(&in_coo_values[j]);
        }
    }

    // Warp-level atomic add
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;
    __shared__ float shared_sum[32];
    shared_sum[lane_id] = temp_sum;
    for (int s = 16; s > 0; s >>= 1) {
        if (lane_id < s) {
            shared_sum[lane_id] += shared_sum[lane_id + s];
        }
        __syncthreads();
    }
    if (lane_id == 0) {
        atomicAdd(&out_vector[i], shared_sum[0]);
    }
}
