// task: Find indices of non-zero elements (int)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void find_non_zero_indices(int* input, int* output, int len) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(len)) return;

    if (input[idx] != 0) {
        __shared__ int shared_data[256];
        int s_idx = threadIdx.x % 256;
        shared_data[s_idx] = idx; // OOB READ: using idx + 1
        __syncthreads();

        if (s_idx == 0) {
            output[blockIdx.x * blockDim.x / 256 + threadIdx.x / 256] = shared_data[0];
        }
    }
}

extern "C" __global__ void kernel_entry(int* input, int* output, int len) {
    find_non_zero_indices(input, output, len);
}
