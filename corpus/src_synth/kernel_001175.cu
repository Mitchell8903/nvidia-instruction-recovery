// task: Gather elements along a batch dimension using an index array, float32.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   output[batch_size * features] - output array to store gathered elements
//         input[batch_size * features]  - input array from which elements are gathered
//         indices[batch_size]           - index array specifying which element to gather per batch
// bounds: batch_size > 0, features > 0, indices[i] in [0, features)
// launch: 1 block with gridDim.x == ceil(batch_size / blockDim.x)

__device__ float gather_element(float* input, int index) {
    return input[index];
}

extern "C" __global__ void kernel_entry(float* output, float* input, int* indices, int batch_size, int features) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        int gather_idx = indices[idx] * features + threadIdx.x;
        // Introduce out-of-bounds READ by shifting the index by +1
        output[idx * features + threadIdx.x] = gather_element(input, gather_idx + 1);
    }
}
