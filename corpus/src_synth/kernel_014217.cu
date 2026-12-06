// task: 2D forward Db2 DWT in-place column-wise (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x[0:n-1] - input array, n - size of the array
// bounds: n must be a power of 2
// launch: (1, 1), grid size depends on n

extern "C" __global__ void kernel_entry(float* x, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Perform forward Db2 DWT in-place column-wise
    float a = x[idx];
    float b = x[n / 4 + idx];
    x[n / 2 + idx] = (a - b) * 0.5f;    // Detail
    x[idx] = (a + b) * 0.5f;          // Approximation
}
