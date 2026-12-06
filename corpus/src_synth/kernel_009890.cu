// task: Calculate the expected number of fragment ions for a peptide (int, length-based, `__popc`)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   peptide_length: int, the length of the peptide
// bounds: 0 <= peptide_length <= 1024
// launch: grid-stride loop; safe for all positive grid/block sizes

extern "C" __global__ void kernel_entry(int* result, const int* peptide_length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 1) {
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        *result = __popc(*peptide_length);
    }
}
