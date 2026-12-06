// task: Calculate protein abundance ratios from TMT/iTRAQ data (float, fused division)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float fused_div(float a, float b) {
    return (a * 1e7f) / b;
}

extern "C" __global__ void kernel_entry(const float* tmt_data, float* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        float ratio = fused_div(tmt_data[idx * 2], tmt_data[idx * 2 + 1]);
        output[idx + 1] = ratio; // Injected OOB WRITE
    }
}
