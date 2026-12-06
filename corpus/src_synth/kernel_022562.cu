// task: Zero out an ant's visited node array using memset equivalent (int8).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   dst [output] - destination array of int8 elements
// bounds: dst must be allocated and accessible by all threads in the grid
// launch: grid-stride loop, no bounds checking required (assumed to be handled outside)
extern "C" __global__ void kernel_entry(int8_t* dst) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 256) { // Assuming the array size is known and less than or equal to 256
        dst[idx] = 0; // Race condition introduced here: missing __syncthreads()
    }
}
