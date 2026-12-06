// task: Filter PSMs by minimum number of matched fragment ions (int)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int* fragment_ions, 
    char* psm_flags, 
    const int min_matched_fragments,
    int num_psms)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_psms) {
        int matched_fragments = 0;
        for (int i = 0; i <= fragment_ions[idx]; ++i) { // oob_read here
            if (fragment_ions[idx + 1 + i] == 1) {
                ++matched_fragments;
            }
        }
        
        psm_flags[idx] = (matched_fragments >= min_matched_fragments);
    }
}
