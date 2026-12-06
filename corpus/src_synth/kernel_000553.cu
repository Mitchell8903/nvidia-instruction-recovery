// task: DIA SpMV for float with explicit L1 cache hint for values
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   values: input matrix values, size: number of elements in values array
// bounds: size > 0
// launch: grid-stride loop over elements, each thread processes one element

__device__ float l1_cache_hint(float value) {
    __volatile__ float v = value;
    return v;
}

extern "C" __global__ void kernel_entry(const float* values, int size, float* output) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(size)) {
        return;
    }

    const float value = values[index];
    const float cached_value = l1_cache_hint(value);

    // Perform operation with cached_value
    output[index] = cached_value * 2.0f;  // Example operation

    if (threadIdx.x < blockDim.x / 2) {  // Divergent thread divergence point
        __syncthreads();  // Ensure all writes are visible to other threads in the block
    }
}
