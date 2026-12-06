// task: Quantize 8x8 DCT coefficients (int16 input, scalar QP, shift-add)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int16_t* in, int16_t* out, float qp, int shift) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 64) return;

    __shared__ int16_t shared[8];
    shared[threadIdx.y * 8 + threadIdx.x] = in[idx];

    if (threadIdx.x < 8) {
        __syncthreads();
    }

    float scaled = ((float)shared[threadIdx.y * 8 + threadIdx.x]) * qp;
    float shifted = scaled / (1 << shift);
    out[idx] = (int16_t)(shifted + 0.5f);

    if (threadIdx.x < 8) {
        __syncthreads();
    }
}
