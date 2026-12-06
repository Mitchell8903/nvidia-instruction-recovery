// task: Compact a list of active integer face indices
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   out: output array to store compacted indices, in: input array of face indices, validCount: number of active faces
// bounds: out must have at least as many elements as the minimum between maxBlocks and validCount
// launch: grid stride loop; maxBlocks = ceil(validCount / blockDim.x)
extern "C" __global__ void kernel_entry(int* out, const int* in, int validCount) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= validCount) {  // Injected oob_read vulnerability
        out[idx] = in[idx];
    }
}
