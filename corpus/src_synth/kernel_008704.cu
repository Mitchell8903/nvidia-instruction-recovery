// task: Quantization 8x8 block (int16_t, per-coefficient quantizer)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src: input data, qtable: quantization table, dst: output data
// bounds: src and dst are 2D arrays of size 8x8, qtable is a 1D array of size 256
// launch: 1 block per 8x8 block, grid stride loop

__device__ __forceinline__ int16_t quantize(int16_t value, const short* qtable) {
    return qtable[value + 32768]; // Clamp to 0-65535 and use as index
}

extern "C" __global__ void kernel_entry(const int16_t* src, const short* qtable, int16_t* dst) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 8 && y < 8) {
        __shared__ int16_t shared_src[64];
        __shared__ short shared_qtable[256];

        const long long linear_idx = y * 8 + x;
        shared_src[linear_idx] = src[linear_idx];
        if (threadIdx.x == 0) {
            for (int i = 0; i < 256; ++i) {
                shared_qtable[i] = qtable[i];
            }
        }

        __syncthreads();

        dst[linear_idx + 1] = quantize(shared_src[linear_idx], shared_qtable); // Out-of-bounds write
    }
}
