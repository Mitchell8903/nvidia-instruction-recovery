// task: Remesh triangle strips into optimized triangle lists (uint indices)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const uint* inputStrips,  // [in] input triangle strips (3 indices per strip)
    uint* outputList,        // [out] output triangle list (3 indices per triangle)
    const int* stripLengths, // [in] lengths of each input strip
    const int numStrips        // [in] number of input strips
) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= numStrips) return;

    const uint* strip = &inputStrips[index * 3];
    const int length = stripLengths[index];

    for (int i = 0; i < length - 2; ++i) {
        outputList[index * (length - 2) + i] = strip[i];
        outputList[index * (length - 2) + i + length - 3] = strip[i + 1];
        outputList[index * (length - 2) + i + length - 2] = strip[length - 2]; // OOB write
    }
}
