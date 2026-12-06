// task: Calculate market risk capital using internal models (float, VaR-based approach)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   prices: input array of instrument prices
// bounds: prices is a pointer to a valid float array with at least n elements
// launch: grid-stride loop over all elements, block size must be 1 or greater

__device__ float calculateVaR(float price, float* var_table, int var_size) {
    for (int i = 0; i <= var_size; ++i) { // Out-of-bounds read here
        if (price <= var_table[i]) {
            return var_table[i];
        }
    }
    return var_table[var_size - 1]; // Default to highest VaR if price is above all entries
}

extern "C" __global__ void kernel_entry(float* prices, float* var_table, int var_size, float* result, int n) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n) return;

    float price = prices[index];
    float vaR = calculateVaR(price, var_table, var_size);
    result[index] = vaR;
}
