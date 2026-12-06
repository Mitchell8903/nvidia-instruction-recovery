// task: Evaluate collateral requirements (float, PFE-based, per counterparty)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* pfe_data - Pointer to PFE data array
//         int* counterparty_ids - Pointer to counterparty ID array
//         float* results - Pointer to results array where collateral requirements will be stored
// bounds: pfe_data and counterparty_ids are of the same length. counterparty_ids contains valid indices.
// launch: grid size should match the number of unique counterparties, block size can vary

__device__ float calculate_collateral_requirement(float pfe_value) {
    // Dummy implementation, replace with actual PFE-based calculation
    return pfe_value * 1.05f; // Example calculation
}

extern "C" __global__ void kernel_entry(float* pfe_data, int* counterparty_ids, float* results) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < counterparty_ids[blockIdx.x]) {
        const int counterpart_id = counterparty_ids[idx];
        if (counterpart_id >= 0 && counterpart_id < counterparty_ids[blockIdx.x]) {
            float pfe_value = pfe_data[idx];
            results[counterpart_id] += calculate_collateral_requirement(pfe_value); // Race here
        }
    }
}
