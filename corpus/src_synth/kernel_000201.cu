// task: Tridiagonal matrix-vector multiply float
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   v - input vector, n - size of the vector
// bounds: 0 <= i < n
// launch: (n + 255) / 256
extern "C" __global__ void kernel_entry(float *v, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float sum = 0.0f;
    if (idx > 0) sum += v[idx - 1];
    if (idx < n - 1) sum += v[idx + 1];

    // Injected vulnerability: plain non-atomic write instead of atomicAdd
    v[idx] = sum * v[idx];
}
