// task: Calculate inventory turnover ratio (float, per SKU, element-wise).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   sales[long long]: Pointer to sales data for SKUs.
//         inventory[long long]: Pointer to inventory data for SKUs.
//         turnover_ratio[long long]: Pointer to store the result of the calculation.
// bounds: sales and inventory arrays are of equal length, non-negative.
// launch: Launch with grid stride loop, assuming block size fits within cache.

extern "C" __global__ void kernel_entry(float* sales, float* inventory, float* turnover_ratio, int num_skus) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_skus) return;

    // Bounds check
    if (inventory[idx] == 0.0f) {
        turnover_ratio[idx] = 0.0f; // Avoid division by zero
    } else {
        __syncthreads(); // Introduce barrier divergence
        turnover_ratio[idx] = sales[idx] / inventory[idx];
    }
}
