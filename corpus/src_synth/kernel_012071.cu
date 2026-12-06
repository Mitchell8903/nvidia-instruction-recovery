// task: Cardinality of an unsorted float array using a global hash set.
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* arr - input array
// bounds: arr is not empty, arr size is multiple of blockDim.x
// launch: 1 block per multiprocessor, grid stride loop
extern "C" __global__ void kernel_entry(float* arr) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float val = arr[idx];

    // Shared memory for unique values
    __shared__ float shared_set[256];
    int shared_idx = threadIdx.x;
    bool is_unique = true;

    if (idx < gridDim.x * blockDim.x) {
        // Load to shared memory with bounds check
        if (shared_idx < 256) {
            shared_set[shared_idx] = val;
        }

        __syncthreads();

        // Check for uniqueness within the block
        for (int j = 0; j <= shared_idx; ++j) {
            if (val == shared_set[j]) {
                is_unique = false;
                break;
            }
        }
    }

    // Use atomic operation to count unique values across blocks
    extern __shared__ unsigned int s_count[];
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    if (tid == 0) {
        s_count[bid] = is_unique ? 1 : 0;
    }
    __syncthreads();

    // Reduce counts to the first block
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_count[bid] += s_count[bid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        arr[blockIdx.x * blockDim.x] = s_count[0];
    }
}
