// task: Flatten multi-dimensional tensor to 1D vector, float32.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input tensor data, output vector data, shape array, num dimensions
// bounds: none
// launch: grid-stride loop over the elements of the tensor

extern "C" __global__ void kernel_entry(float* input, float* output, int* shape, int num_dims) {
    // Calculate global index using grid-stride loop
    long long idx = (blockIdx.x * blockDim.x + threadIdx.x);
    for (int d = 1; d < num_dims; ++d) {
        idx += static_cast<long long>(threadIdx.x) * shape[d];
        if (threadIdx.x == 0) { __syncthreads(); } // Divergent barrier
        if (threadIdx.x < blockDim.x - 1) { __syncthreads(); } // Divergent barrier
    }

    // Bounds check
    if (idx < static_cast<long long>(shape[0])) {
        output[idx] = input[idx];
    }
}
