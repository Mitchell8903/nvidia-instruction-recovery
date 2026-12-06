// task: Update well status (e.g., open/closed) based on threshold (int8)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* well_status, int8_t* thresholds, int32_t num_wells) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx >= num_wells) return;  // Removed the bounds check

    char new_status = well_status[idx];
    int8_t threshold = thresholds[idx];

    if (new_status == 1 && threshold < 0) {
        new_status = 0;
    } else if (new_status == 0 && threshold > 0) {
        new_status = 1;
    }

    __syncthreads();
    well_status[idx + 1] = new_status;  // Shifted the write index by +1
}
