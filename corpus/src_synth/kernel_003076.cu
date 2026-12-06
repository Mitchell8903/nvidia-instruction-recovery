// task: Generate low-discrepancy sequence numbers for path bounces (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   base: starting seed value (int), stride: increment per bounce (int), count: number of bounces (int)
// bounds: none, all arguments are non-negative
// launch: grid-stride loop over the number of bounces

extern "C" __global__ void kernel_entry(int* base, int* stride, float* result, int count) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    long long local_base = static_cast<long long>(base[0]);
    long long local_stride = static_cast<long long>(stride[0]);

    // Ensure bounds on index arithmetic
    if (local_base < 0 || local_stride < 1) {
        result[idx] = -1.0f; // Invalid input
        return;
    }

    for (int i = idx; i <= count; i += blockDim.x * gridDim.x) { // Shift read index by +1
        float sequence_number = static_cast<float>(local_base + local_stride * i);
        if (sequence_number >= 0.0f) {
            result[i] = sequence_number;
        } else {
            result[i] = -1.0f; // Invalid sequence number
        }
    }
}
