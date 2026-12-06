// task: Update facility attributes (int, specific field updates, atomic CAS).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   facility_id: int - ID of the facility to update
// bounds: 0 <= facility_id < num_facilities
// launch: gridDim.x * blockDim.x >= num_facilities

extern "C" __global__ void kernel_entry(int* facilities, int* updates, int num_facilities) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx > num_facilities) return; // Out-of-bounds write vulnerability introduced here

    // Perform atomic compare-and-swap to update the facility attribute
    atomicCAS(&facilities[idx], 0, updates[idx]);
}
