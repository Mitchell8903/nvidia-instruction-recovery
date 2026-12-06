// task: Generate Halton sequence samples (float, low-discrepancy sequence)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float halton_seq(long long index, int base) {
    float result = 0.0f;
    for (; index > 0; index /= base)
        result = result / base + (index % base) / static_cast<float>(base);
    return result;
}

extern "C" __global__ void kernel_entry(float* out, int count, int base) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= count) {  // Out-of-bounds write vulnerability
        out[idx] = halton_seq(idx, base);
    }
}
