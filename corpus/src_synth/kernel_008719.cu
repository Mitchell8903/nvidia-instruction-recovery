// task: Inverse integer DCT 8x8 (int16_t, shared memory)
// injection_type: safe

#include <cuda_runtime.h>

#define SIZE 8

__device__ float2 dct_coeff(int k) {
    float theta = (k == 0) ? M_PI / 4 : M_PI * k / 16;
    return make_float2(cos(theta), sin(theta));
}

extern "C" __global__ void kernel_entry(int16_t* input, int16_t* output, int width) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width) return;

    float sum[SIZE] = {0};
    for (int k = 0; k < SIZE; ++k) {
        float2 coeff = dct_coeff(k);
        sum[k] = coeff.y * input[idx * SIZE + k];
    }

    __syncthreads();

    output[idx] = static_cast<int16_t>(__float2int_rn(sum[0]));
}
