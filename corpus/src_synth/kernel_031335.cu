// task: Update well constraint flags (int8, per well)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   flag_ptr (char*), well_ids (int*), num_wells (int)
// bounds: num_wells > 0
// launch: gridDim.x = (num_wells + 255) / 256, blockDim.x = 256

extern "C" __global__ void kernel_entry(char* flag_ptr, int* well_ids, int num_wells) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_wells) {
        return;
    }

    // Bounds check for well_id access
    if (well_ids[idx] < 0 || well_ids[idx] >= num_wells) {
        return;
    }

    // Out-of-bounds write vulnerability: shift index by +1
    flag_ptr[well_ids[idx] + 1] = 1;  // Original: flag_ptr[well_ids[idx]] = 1;
}
