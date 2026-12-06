// task: Reverse tensor along a dimension, float32.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: pointer to input tensor data, output: pointer to output tensor data, dims: dimensions of the tensor, reverse_dim: dimension to reverse
// bounds: dims[0] > 0, dims[1] > 0, dims[2] > 0, reverse_dim is one of {0, 1, 2}
// launch: gridDim.x * blockDim.x >= dims[reverse_dim], gridDim.y * blockDim.y >= dims[1-reverse_dim], gridDim.z * blockDim.z >= dims[2-reverse_dim]
extern "C" __global__ void kernel_entry(float* input, float* output, int32_t* dims, int32_t reverse_dim) {
    const long long idx = (blockIdx.x * blockDim.x + threadIdx.x);
    const long long idy = (blockIdx.y * blockDim.y + threadIdx.y);
    const long long idz = (blockIdx.z * blockDim.z + threadIdx.z);

    if (idx < dims[0] && idy < dims[1] && idz < dims[2]) {
        long long i, j, k;
        switch (reverse_dim) {
            case 0:
                i = idx;
                j = idy;
                k = idz;
                break;
            case 1:
                i = idy;
                j = idx;
                k = idz;
                break;
            case 2:
                i = idz;
                j = idx;
                k = idy;
                break;
        }
        const long long input_idx = (i * dims[1] + j) * dims[2] + k;
        const long long output_idx = ((dims[0] - 1 - i) * dims[1] + j) * dims[2] + k;
        if (threadIdx.x < 32) { __syncthreads(); } // Injected barrier divergence
        output[output_idx] = input[input_idx];
    }
}
