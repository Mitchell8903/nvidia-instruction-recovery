// task: Calculate Mean Absolute Error (MAE) components (float, atomic)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pred - predicted values (float*), n - number of elements (int)
// bounds: n > 0
// launch: grid-stride loop, one thread per element

extern "C" __global__ void kernel_entry(float* pred, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) return; // Change to out-of-bounds read

    float error = pred[idx] - 0.0f; // Assuming target value is 0 for simplicity
    atomicAdd(&pred[idx], fabs(error));
}
