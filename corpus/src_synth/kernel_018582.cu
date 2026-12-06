// task: Batched gather of non-contiguous elements (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   base: Pointer to the base array from which to gather elements
//         indices: Array of indices specifying which elements to gather
//         output: Array where gathered elements will be stored
// bounds: base and indices have same length, output is at least as long as indices
// launch: gridDim.x = ceil(numIndices / blockDim.x)
extern "C" __global__ void kernel_entry(float* base, int* indices, float* output, int numIndices) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numIndices) {
        const int index = indices[idx];
        if (index >= 0 && index < numIndices) {
            // Injected WAW data race
            output[0] = base[index]; // Non-atomic write instead of atomicAdd/Exch/CAS
        } else {
            output[idx] = 0.0f; // Handle out-of-bounds indices
        }
    }
}
