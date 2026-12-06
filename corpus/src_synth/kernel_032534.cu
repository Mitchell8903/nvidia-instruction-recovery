// task: Ligand atom-type mapping (int, lookup table, batched)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   ligands: input ligand types (batch of integers)
// bounds: 0 <= ligand < lut_size for all indices in the batch
// launch: gridDim.x * blockDim.x must be >= batch_size

extern "C" __global__ void kernel_entry(int* output, const int* ligands, const int* lut, int lut_size, int batch_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < batch_size) {
        int ligand = ligands[idx];
        // Intentionally remove the bounds check to introduce OOB write
        output[idx] = lut[ligand]; 
    }
}
