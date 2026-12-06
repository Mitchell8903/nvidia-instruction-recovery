// task: Evaluate fitness of int8 chromosomes, counting occurrences of specific values.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   chromosome: int8_t*, length: int, target_value: int8_t, count: int*
// bounds: 0 <= start_idx < length, 0 <= end_idx <= length
// launch: grid-stride loop with valid bounds assumptions

extern "C" __global__ void kernel_entry(int8_t* chromosome, int length, int8_t target_value, int* count) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx > length) return;  // Change '<' to '>'

    if (chromosome[idx] == target_value) {
        atomicAdd(count, 1);
    }
}
