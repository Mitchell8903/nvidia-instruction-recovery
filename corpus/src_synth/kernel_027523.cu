// task: Inverse quantize 4x4 DCT coefficients (int16 input, per-block QP)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ __forceinline__ float inverse_quantize(int16_t dct_coeff, int QP) {
    return dct_coeff * (QP + 8.0f);
}

extern "C" __global__ void kernel_entry(const short* input_dct, char* output_qp, int width, int height) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height || col >= width) return;

    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            const int index = row * width + col;
            if (threadIdx.x == 0) { __syncthreads(); }
            output_qp[index] = static_cast<char>(inverse_quantize(input_dct[index], blockIdx.z));
        }
    }
}
