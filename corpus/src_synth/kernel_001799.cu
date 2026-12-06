// task: In-place tensor slicing for float32
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src (input tensor), dst (output tensor), offset (start index), size (number of elements)
// bounds: src and dst must be aligned; 0 <= offset <= length(src); 0 <= size <= length(src) - offset
// launch: grid-stride loop; linear memory access; static shared memory usage
extern "C" __global__ void kernel_entry(float* src, float* dst, int offset, int size) {
    const long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= size) return;

    // Calculate the global index in the source tensor
    long long src_idx = global_idx + offset;

    // Introduce barrier divergence
    if (threadIdx.x < 128) {
        __syncthreads();
    }

    // Access the source and destination tensors safely
    dst[global_idx] = src[src_idx];
}
