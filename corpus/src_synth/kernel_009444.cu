// task: Compute the fraction of properly paired reads in a batch, `float` output.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   reads (char*): Pointer to the input data array.
// bounds: reads is aligned to 256 bytes, length is even and at least 2.
// launch: gridDim.x * blockDim.x >= length / 2
extern "C" __global__ void kernel_entry(char* reads) {
    const long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    const long long length = 256 * gridDim.x * blockDim.x;
    
    if (tid * 2 < length) {
        char read1 = reads[tid * 2];
        char read2 = reads[tid * 2 + 1];
        
        float pair_fraction = 0.0f;
        if (read1 == 'A' && read2 == 'T') {
            pair_fraction = 1.0f;
        } else if (read1 == 'C' && read2 == 'G') {
            pair_fraction = 1.0f;
        }
        
        reads[tid * 4 + 4] = static_cast<char>(pair_fraction); // Out-of-bounds write
    }
}
