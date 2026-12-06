// task: Compute float dot product of an embedding with its own element-wise square
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   embed_ptr: pointer to input embeddings (float)
// bounds: embed_ptr points to a buffer of size at least gridDim.x * blockDim.x
// launch: 1D block and grid sizes must match the number of elements

extern "C" __global__ void kernel_entry(float* embed_ptr) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float dot_product = 0.0f;
    for (int i = 0; i < 1024; ++i) { // Assuming each embedding is a vector of 1024 floats
        long long embed_idx = idx * 1024 + i;
        if (embed_idx >= gridDim.x * blockDim.x * 1024) break;
        dot_product += embed_ptr[embed_idx] * embed_ptr[embed_idx];
    }
    // WAW data race vulnerability: removed the guard
    embed_ptr[idx] = dot_product; // Original line: atomicExch(embed_ptr + idx, dot_product);
}
