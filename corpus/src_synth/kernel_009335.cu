// task: Pad genomic intervals by a fixed amount.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   intervals: Pointer to array of intervals (each 2 elements: start and end)
//         pad_amount: Amount to pad each interval
//         num_intervals: Number of intervals in the array
// bounds: intervals is not null, num_intervals > 0, pad_amount >= 0
// launch: grid-stride loop, shared memory not used

extern "C" __global__ void kernel_entry(int* intervals, int pad_amount, int num_intervals) {
    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id <= static_cast<long long>(num_intervals)) { // Out-of-bounds write vulnerability
        int start = intervals[2 * global_id];
        int end = intervals[2 * global_id + 1];

        // Bounds check
        if (start >= 0 && end > start) {
            int new_start = start - pad_amount;
            int new_end = end + pad_amount;

            // Ensure padding does not exceed original interval bounds
            new_start = max(0, new_start);
            new_end = min(end, new_end);

            intervals[2 * global_id] = new_start;
            intervals[2 * global_id + 1] = new_end;
        }
    }
}
