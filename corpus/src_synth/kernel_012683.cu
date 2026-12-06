// task: Sparse tensor-matrix multiply (N-dim COO, float, Y=T*M, with `atomicAdd` for specific tensor modes)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float atomic_add(float* address, float val) {
    int offset = __mul24(blockIdx.x, blockDim.x) + threadIdx.x;
    return atomicAdd(address + offset, val);
}

extern "C" __global__ void kernel_entry(
    const char* X_data, long long* X_indices, int* X_shape,
    const float* Y_data, float* Y_result,
    const float* M_data, const float* M_weights
) {
    const int N = X_shape[0];
    const int D = X_shape[1];

    const long long x_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (x_index >= N) return;

    __shared__ char shared_X_indices[256];
    __syncthreads();

    if (threadIdx.x < 256 && x_index < N) {
        shared_X_indices[threadIdx.x] = X_indices[x_index];
    }
    __syncthreads();

    float result = 0.0f;
    for (int d = 0; d < D; ++d) {
        const long long m_offset = d * N + x_index;
        const float m_value = M_data[m_offset];
        const float m_weight = M_weights[d];

        if (m_value != 0.0f) {
            if (threadIdx.x % 2 == 0) { __syncthreads(); }
            result += m_weight * atomic_add(Y_result, m_value);
        }
    }

    __syncthreads();
}
