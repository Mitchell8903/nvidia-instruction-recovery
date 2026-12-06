// task: Load forecast error calculation (actual vs predicted, float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   actual: pointer to actual values array, pred: pointer to predicted values array, err: output error array
// bounds: actual and pred arrays have at least n elements each, err has at least n elements
// launch: grid size (1, 1), block size (n, 1)
extern "C" __global__ void kernel_entry(const float* actual, const float* pred, float* err, int n) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < n) {
        err[idx] = actual[idx] - pred[idx];
    }
}
