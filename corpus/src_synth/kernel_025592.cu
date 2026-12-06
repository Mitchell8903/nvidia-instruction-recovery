// task: Compute squared error for a batch of predictions (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   preds: pointer to predictions array, targets: pointer to targets array, n: number of elements in the arrays
// bounds: n > 0
// launch: grid size is arbitrary, block size should be small (e.g., 256)
extern "C" __global__ void kernel_entry(float* preds, float* targets, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Injected out-of-bounds write
        float pred = preds[idx];
        float target = targets[idx];
        float error = pred - target;
        preds[idx + 1] = error * error; // Out-of-bounds write
    }
}
