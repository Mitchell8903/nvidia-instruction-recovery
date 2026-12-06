// task: 1D forward Db2 DWT with fused absolute value (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x: input array, y: output array, n: length of array
// bounds: n must be a power of 2
// launch: gridDim.x * blockDim.x >= n

__device__ float abs_val(float val) {
    return val < 0 ? -val : val;
}

extern "C" __global__ void kernel_entry(float* x, float* y, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Forward Db2 DWT with fused absolute value
    for (int s = 1; s < n; s *= 2) {
        __syncthreads();
        float a = x[idx];
        float b = idx % (2 * s) == 0 ? x[idx + s] : 0;
        y[idx] = abs_val(a - b);
        idx += n / (s * 2);
    }
}
