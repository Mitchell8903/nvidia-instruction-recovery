// task: Quantize 4x4 DCT coefficients (int16 input, per-MB QP table)
// injection_type: safe

#include <cuda_runtime.h>

// args:   src: input DCT coefficients, qps: per-MB QP table, dst: output quantized DCT coefficients
// bounds: src and qps must be allocated with at least 16 elements, dst must be allocated with at least 16 elements
// launch: grid stride loop; 4x4 blocks

__device__ int16_t quantize(int16_t val, int qp) {
    if (qp == 0) return 0;
    float scale = 1.0f / qp;
    float scaled_val = static_cast<float>(val) * scale;
    return static_cast<int16_t>(floor(scaled_val + 0.5f));
}

extern "C" __global__ void kernel_entry(int16_t* src, int* qps, int16_t* dst) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 4 || y >= 4) return;

    const int index = y * 4 + x;
    dst[index] = quantize(src[index], qps[y]);
}
