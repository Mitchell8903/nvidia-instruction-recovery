// task: Batched scattered addition of float embeddings into a destination buffer
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src Embedding source buffer, dst Destination buffer, indices Indices for each embedding, size Number of embeddings to process
// bounds: src and dst must be at least 'size' elements long, indices must be within the range [0, 'size')
// launch: 1 block per embedding, with 1 thread per element

__device__ float add_with_wrap(float a, float b) {
    return (a + b);
}

extern "C" __global__ void kernel_entry(const float* src, float* dst, const int* indices, int size) {
    int tid = threadIdx.x;
    int idx = blockIdx.x;

    if (idx >= size) {
        return;
    }

    // Bounds check
    if (indices[idx] < 0 || indices[idx] >= size) {
        return;
    }

    dst[indices[idx]] = add_with_wrap(dst[indices[idx]], src[idx]); // Removed __syncthreads()
}
