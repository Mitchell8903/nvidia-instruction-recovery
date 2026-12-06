// task: SPECT projector matrix generation, float, sparse matrix elements
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   proj_params - projection parameters in shared memory
// bounds: proj_params is valid for all indices
// launch: grid stride loop with 1 block and multiple threads per block
extern "C" __global__ void kernel_entry(float* output, const float* input, const float* proj_params) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1024) return; // Assuming max 1024 elements for simplicity

    float result = 0.0f;
    for (int i = 0; i <= 3; ++i) { // Out-of-bounds read: change '<' to '<='
        result += input[idx * 3 + i] * proj_params[i];
    }
    output[idx] = result;
}
