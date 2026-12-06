// task: Calculate portfolio level VaR (float, historical simulation on P&L vector)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pl: float* - pointer to the P&L vector, n: int - number of elements in the P&L vector, confidence_level: float - confidence level for VaR calculation
// bounds: n > 0, 0.0 < confidence_level <= 1.0
// launch: grid-stride loop, n threads per block

extern "C" __global__ void kernel_entry(float* pl, int n, float confidence_level) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Sort the P&L vector
    for (int i = 0; i < n - 1; ++i) {
        if (pl[idx] > pl[i]) {
            float temp = pl[idx];
            pl[idx] = pl[i];
            pl[i] = temp;
        }
    }

    // Calculate the VaR
    int rank = static_cast<int>(n * confidence_level);
    float var = pl[rank - 1];

    // Write the result back to global memory (assuming a single thread writes the result)
    if (idx == 0) {
        *(pl + n) = var; // Store VaR at position n
    }
}
