// task: Calculate residuals (y_true - y_pred) for `int8` predictions compared to `float` true values.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   y_true_ptr: pointer to float true values array, y_pred_ptr: pointer to int8 predicted values array, residuals_ptr: pointer to output residuals array, n_elements: number of elements in arrays
// bounds: y_true_ptr and y_pred_ptr must be valid pointers for the entire range [0, n_elements). residuals_ptr must be a valid pointer for the entire range [0, n_elements).
// launch: gridDim.x * blockDim.x >= n_elements

extern "C" __global__ void kernel_entry(float* y_true_ptr, int8_t* y_pred_ptr, float* residuals_ptr, int n_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        float y_true = y_true_ptr[idx];
        int8_t y_pred = y_pred_ptr[idx];
        if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
        residuals_ptr[idx] = y_true - static_cast<float>(y_pred);
    }
}
