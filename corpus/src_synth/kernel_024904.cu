// task: Apply early stopping criteria check based on validation loss (float).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float clamp(float value, float min_val, float max_val) {
    return fminf(fmaxf(value, min_val), max_val);
}

extern "C" __global__ void kernel_entry(int* early_stop_flag, const float* validation_loss_history, int history_length, float stopping_threshold) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= history_length) return;

    // Early stopping criteria
    if (validation_loss_history[idx] < stopping_threshold) {
        early_stop_flag[0] = 1; // Set flag to indicate early stop
        __syncthreads();
        return; // Exit thread early
    }

    // Out-of-bounds write vulnerability
    early_stop_flag[history_length] = 2; // Write out of bounds
}
