// task: 3DES decrypt N blocks (batched, multiple independent operations)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char *data, char *key, int n_blocks) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const long long idx = (long long)bid * blockDim.x + tid;

    if (idx <= n_blocks) { // Modified line to introduce out-of-bounds read
        // Perform 3DES decryption on the data block at index 'idx'
        // Assuming 'data' is properly aligned and bounds-checked
        // Key should be a constant or shared across threads for this operation
        // Decryption logic here...
    }
}
