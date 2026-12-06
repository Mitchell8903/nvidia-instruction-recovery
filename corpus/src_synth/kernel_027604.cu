// task: Write variable-length code to global bitstream (atomic append)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* output, int* offsets, const char* input, int num_elements)
{
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_elements) return;

    int old_offset = atomicAdd(offsets, 1);
    int new_offset = old_offset + 1;

    if (new_offset > 256) {
        // Handle overflow, e.g., by logging an error or skipping the write
        return;
    }

    output[old_offset] = input[tid];
}
