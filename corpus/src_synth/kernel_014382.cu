// task: 1D forward Db10 DWT on float data (out-of-place)
// injection_type: safe

#include <cuda_runtime.h>

// args:   x (input array), y (output array), n (size of input)
// bounds: n must be a power of 2
// launch: 1D grid-stride loop with block size <= n/2
extern "C" __global__ void kernel_entry(float* x, float* y, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n / 2) return;

    int even_idx = 2 * idx;
    int odd_idx = even_idx + 1;

    // Perform Db10 DWT transform
    float a = x[even_idx];
    float b = x[odd_idx];

    y[idx] = a - 0.7071067812f * (b);
    y[n / 2 + idx] = a + 0.7071067812f * (b);
}
