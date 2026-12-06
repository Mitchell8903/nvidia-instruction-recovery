// task: Linear search `float` array for all occurrences, storing indices via stream compaction
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   target (searched value), values (input array), num_values (size of input array), output_indices (output array)
// bounds: target is float, values and output_indices are pointer to float and int respectively, num_values > 0
// launch: grid-stride loop over input array

extern "C" __global__ void kernel_entry(float target, const float* values, int num_values, int* output_indices) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_values) {  // Remove or weaken the bounds guard
        if (values[idx] == target) {
            atomicAdd(output_indices, 1);
        }
    }
}
