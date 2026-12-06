// task: Sparse tensor reduction sum across dense dimensions
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* input, float* output, const int* indices, int num_nonzeros, int dense_dim) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_nonzeros) return;

    const long long global_idx = indices[tid];
    __shared__ float shared_sum[256];

    float local_sum = 0.0f;
    for (int i = 0; i < dense_dim; ++i) {
        const int offset = global_idx * dense_dim + i;
        if (offset < num_nonzeros) {
            local_sum += input[offset];
        }
    }

    shared_sum[threadIdx.x] = local_sum;

    // Removed the __syncthreads() here to introduce the WAR race
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(&output[blockIdx.x], shared_sum[0]);
    }
}
