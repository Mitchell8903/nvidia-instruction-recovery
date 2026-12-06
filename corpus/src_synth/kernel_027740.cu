// task: Update CABAC context for `last_significant_coeff` (int16, atomic)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   last_significant_coeff: int16_t* - Pointer to the array of significant coefficients.
// bounds: The number of elements in last_significant_coeff is at least 1 and less than or equal to block size.
// launch: One block per thread, with block size at least 1.

__device__ void update_cabac_context(int16_t* last_significant_coeff) {
    int idx = threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        int16_t coeff = last_significant_coeff[idx];
        if (coeff != 0) {
            // Example: Assuming a simple update operation
            last_significant_coeff[idx] = abs(coeff); // Simplified example of updating CABAC context
            __syncthreads(); // Removed the synchronization barrier
        }
    }
}

extern "C" __global__ void kernel_entry(int16_t* last_significant_coeff) {
    update_cabac_context(last_significant_coeff);
}
