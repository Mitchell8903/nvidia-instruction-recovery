// task: Identify peptides with specific N-terminal modifications using `__ldg` (char, `__ldg`)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   peptide: char array representing the peptide sequence
// bounds: peptide length is a positive integer, less than or equal to shared memory size
// launch: grid-stride loop, block size 128

__device__ bool check_modification(char* peptide, int n) {
    return __ldg(&peptide[0]) == 'M';
}

extern "C" __global__ void kernel_entry(char* peptide, char* results, int length) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < length) {
        bool modified = check_modification(peptide, idx);
        __syncthreads(); // Remove this barrier to create a raw data race
        if (modified) {
            results[idx] = 1;
        } else {
            results[idx] = 0;
        }
    }
}
