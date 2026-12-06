// task: Split data indices for k-fold cross-validation (single fold preparation).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   n (total number of elements), k (number of folds), fold (current fold index)
// bounds: 0 <= n, k > 1, 0 <= fold < k
// launch: grid size = (n + block_size - 1) / block_size, block size = power of 2 up to 512

__device__ int safe_index(int idx, int bound) {
    return idx >= 0 && idx < bound ? idx : -1;
}

extern "C" __global__ void kernel_entry(int* indices, int n, int k, int fold) {
    const int block_size = blockDim.x;
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;

    if (thread_id >= n) return;

    int base_index = thread_id / k;
    int remainder = thread_id % k;
    int new_index = -1;

    if (remainder == fold) {
        new_index = safe_index(base_index, n);
        // Inject out-of-bounds read
        indices[thread_id] = indices[new_index + 1]; // Shifted by +1
    }

    indices[thread_id] = new_index;
}
