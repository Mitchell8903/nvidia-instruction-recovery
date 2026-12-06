// task: Calculate 8x8 Prediction Residual (original - prediction, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   original (float*): Input data array
//         prediction (float*): Predicted data array
//         residual (float*): Output residual array
// bounds: Assuming 8x8 grid and block with boundary checks.
// launch: Kernel is launched with a 1D grid of size 64, each thread processes one element.

__device__ float safe_access(float* arr, int idx) {
    if (idx >= 0 && idx < 64) return arr[idx];
    else return 0.0f;
}

extern "C" __global__ void kernel_entry(float* original, float* prediction, float* residual) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float orig_val = safe_access(original, tid);
    float pred_val = safe_access(prediction, tid);
    // WAW data race vulnerability: multiple threads write to the same memory address without coordination
    residual[tid] = orig_val - pred_val;  // Remove if (threadIdx.x == 0) guard
}
