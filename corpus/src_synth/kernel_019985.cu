// task: Filter list of bonds based on length (float, stream compaction).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* bonds - input array of bond lengths, float* mask - output mask array
// bounds: bonds[0] to bonds[N-1] are valid entries
// launch: grid stride loop; N is multiple of blockDim.x

__device__ bool is_valid_length(float length) {
    return length >= 1.5f && length <= 2.5f;
}

extern "C" __global__ void kernel_entry(float* bonds, float* mask, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        mask[idx] = is_valid_length(bonds[idx]);
    }
}
