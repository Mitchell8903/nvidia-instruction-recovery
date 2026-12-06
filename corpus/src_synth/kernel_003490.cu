// task: Store material ID as `int8` in a compressed hit record (int8)
// injection_type: safe

#include <cuda_runtime.h>

// args:   h_record: Pointer to the start of the shared memory block where hit records are stored
// bounds: The number of hits stored in shared memory is less than or equal to blockDim.x * gridDim.x
// launch: Each thread processes one hit record

extern "C" __global__ void kernel_entry(int8_t* h_record) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= blockDim.x * gridDim.x) {
        return;
    }

    // Assuming each hit record is 1 byte in size
    h_record[idx] = static_cast<int8_t>(idx % 256);  // Store material ID as int8
}
