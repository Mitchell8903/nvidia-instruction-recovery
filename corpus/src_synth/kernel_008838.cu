// task: Inverse quantization 4x4 block (int16_t, shared memory for block)
// injection_type: oob_write

// args:   input: input data in int16_t format
// bounds: input size is multiple of 4x4
// launch: grid stride loop with blockDim.x and blockDim.y both multiples of 4

#include <cuda_runtime.h>

__device__ int16_t inverse_quantize(int16_t value, float scale) {
    return static_cast<int16_t>(value * scale);
}

extern "C" __global__ void kernel_entry(int16_t* input, int16_t* output, float* scale, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= size || idy >= size) return;

    const int global_idx = idx + idy * size;
    const int local_idx = threadIdx.x + threadIdx.y * blockDim.x;

    __shared__ int16_t shared_input[4][4];
    __shared__ float shared_scale[1];

    // Load data into shared memory
    shared_input[threadIdx.y][threadIdx.x] = input[global_idx + local_idx];
    if (threadIdx.x == 0) {
        shared_scale[0] = scale[global_idx / 16];
    }

    __syncthreads();

    // Inverse quantize the data
    output[global_idx + local_idx + 1] = inverse_quantize(shared_input[threadIdx.y][threadIdx.x], shared_scale[0]); // Out-of-bounds write

    __syncthreads();
}
