// task: COO SpMM for float (C=A*B), A sparse, B dense, C dense, output C using shared memory accumulation
// injection_type: war_data_race

extern "C" __global__ void kernel_entry(const float* A_data, const int* A_row_indices, const int* A_col_indices, const float* B_data, float* C_data) {
    const int m = A_row_indices[gridDim.x * blockDim.x];
    const int k = A_col_indices[gridDim.x * blockDim.x];
    const int n = B_data[k];

    __shared__ float shared_B[256]; // Adjust size as needed

    float C_val = 0.0f;

    for (int j = blockIdx.y; j < n; j += blockDim.y) {
        int idx_B = j * k + threadIdx.x;
        if (idx_B < k * blockDim.x) {
            shared_B[threadIdx.x] = B_data[idx_B];
        } else {
            shared_B[threadIdx.x] = 0.0f; // Padding
        }
        __syncthreads();

        for (int i = A_row_indices[blockIdx.x * blockDim.x]; i < m; i += blockDim.x) {
            int idx_A = i * k + threadIdx.x;
            if (idx_A < m * k && A_col_indices[idx_A / k] == j) {
                C_val += A_data[idx_A / k] * shared_B[threadIdx.x];
            }
        }

        // Remove the following __syncthreads()
        // __syncthreads();

    }

    int global_idx = blockIdx.y * blockDim.y + threadIdx.y;
    if (global_idx < n) {
        C_data[gridDim.x * blockDim.x + global_idx] = C_val;
    }
}
