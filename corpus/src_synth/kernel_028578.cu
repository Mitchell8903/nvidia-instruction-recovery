// task: Batched int8 dequantization to float for multiple embedding vectors
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input array of int8_t elements, output: output array of float elements, scale: scaling factor as float, bias: bias as float
// bounds: 0 <= idx < N * D
// launch: gridDim.x = (N + blockDim.x - 1) / blockDim.x, gridDim.y = (D + blockDim.y - 1) / blockDim.y

__device__ void dequantize(int8_t in, float scale, float bias, float& out) {
    out = static_cast<float>(in) * scale + bias;
}

extern "C" __global__ void kernel_entry(const int8_t* input, float* output, float scale, float bias, size_t N, size_t D) {
    long long idx = blockIdx.y * blockDim.y + threadIdx.y;
    idx *= N;
    idx += blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= static_cast<long long>(N * D)) {  // Changed from < to <=
        dequantize(input[idx], scale, bias, output[idx]);
    }
}
