// task: Pack multiple boolean environment flags into a single integer (bool, int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   env_flags: Array of boolean environment flags
// bounds: env_flags must be allocated and accessible on device with at least N elements
// launch: 1D grid-stride loop, N threads

__device__ __forceinline__ int packFlags(bool* env_flags) {
    const int tid = threadIdx.x;
    const int N = blockDim.x;

    // Initialize shared memory
    extern __shared__ char s_data[];
    bool s_flag[32]; // Assuming at most 32 flags per thread for simplicity
    for (int i = 0; i < 32; ++i) {
        s_flag[i] = false;
    }
    __syncthreads();

    if (tid < N && tid * 32 < N) {
        // Load flags into shared memory
        int flag_index = tid * 32;
        for (int i = 0; i < 32 && flag_index + i < N; ++i) {
            s_flag[i] = env_flags[flag_index + i];
        }
    }

    __syncthreads();

    // Pack flags into a single integer
    int packed_flags = 0;
    for (int i = 0; i < 32 && tid * 32 + i < N; ++i) {
        if (s_flag[i]) {
            packed_flags |= (1 << i);
        }
    }

    return packed_flags;
}

extern "C" __global__ void kernel_entry(bool* env_flags, int* output) {
    const int tid = threadIdx.x;
    const int N = blockDim.x * gridDim.x;

    // Use a grid-stride loop
    for (int offset = tid; offset < N; offset += blockDim.x * gridDim.x) {
        int packed_flags = packFlags(env_flags + offset);
        output[offset] = packed_flags;
    }
}
