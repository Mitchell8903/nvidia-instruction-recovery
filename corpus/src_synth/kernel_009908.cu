// task: Compute the Jaccard index between two sparse `int8` feature vectors using `__active_mask` (int, `int8`, `__active_mask`)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x - first sparse vector, y - second sparse vector, activeMask - mask indicating active elements
// bounds: x and y must be of the same length, activeMask must indicate valid indices
// launch: One block per element pair to compare, with blockDim.x = 1

extern "C" __global__ void kernel_entry(const int8_t* __restrict__ x, const int8_t* __restrict__ y, const int* __restrict__ activeMask) {
    int idx = blockIdx.x;
    
    // Bounds check
    if (idx >= gridDim.x) return;

    // Load active elements
    int8_t x_val = 0, y_val = 0;
    if (activeMask[idx]) {
        x_val = x[idx];  // Original line
        y_val = y[idx + 1];  // Out-of-bounds read by shifting index by +1
    }

    // Compute Jaccard index for the pair
    float numerator = __popc(x_val & y_val);
    float denominator = __popc(x_val | y_val);

    if (denominator == 0) {
        // Handle division by zero case
        return;
    }

    float jaccardIndex = numerator / denominator;

    // Output the Jaccard index (assuming output is handled outside the kernel)
}
