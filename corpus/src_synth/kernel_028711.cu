// task: Apply a recurrent cell (simplified, single step) for float embeddings
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   inputs: input embedding, size [batch_size * embed_dim]
// bounds: batch_size > 0, embed_dim > 0
// launch: gridDim.x == (batch_size + block_size - 1) / block_size
extern "C" __global__ void kernel_entry(float* outputs, const float* inputs, int embed_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= embed_dim) return;

    // Simplified recurrent cell: output = input * 0.5
    outputs[idx] = inputs[idx + 1] * 0.5f; // Out-of-bounds read here
}
