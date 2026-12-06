// task: Update sparse coefficients using proximal gradient descent (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* h_data - pointer to host data array of size N
// bounds: N > 0, indices are in [0, N)
// launch: gridDim.x * blockDim.x >= N

__device__ float proximal_gradient(float value, float lambda) {
    if (value < -lambda) return value + lambda;
    if (value > lambda) return value - lambda;
    return 0.0f;
}

extern "C" __global__ void kernel_entry(
    const int* h_indices, // device array of indices
    float* h_values,   // device array of values corresponding to indices
    const int* h_nnz,  // device array of number of non-zero elements per row
    float lambda,      // scalar regularization parameter
    float* h_data,     // host data array to be updated
    int N              // total number of elements in h_data
) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    __shared__ float shared_values[256];

    int start_idx = 0;
    if (bid == 0) start_idx = tid; else start_idx = blockDim.x * bid + tid;

    for (int i = start_idx; i < N; i += blockDim.x * gridDim.x) {
        int idx = h_indices[i];
        float value = h_values[i];

        if (idx >= N) continue;

        shared_values[tid] = proximal_gradient(h_data[idx], lambda);
        if (tid % 2 == 0) __syncthreads();

        if (tid == 0) h_data[idx] = shared_values[0];
    }
}
