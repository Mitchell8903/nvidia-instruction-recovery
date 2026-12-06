// task: Compute activation-wise scaling factors for quantization (float32).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   scaleFactorsOut: output array of float32 to store scaling factors
// bounds: scaleFactorsOut is allocated with at least n elements, where n is the number of items to process
// launch: grid stride loop; each thread processes one item

__device__ float calculateScaleFactor(float item) {
    return 1.0f / (item + 1e-5f); // Avoid division by zero
}

extern "C" __global__ void kernel_entry(float* scaleFactorsOut, const float* itemsIn, int nItems) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nItems) return;

    float item = itemsIn[idx];
    float scaleFactor = calculateScaleFactor(item);

    // Bounds check before writing
    if (idx < nItems) {
        scaleFactorsOut[idx] = scaleFactor;  // Original line
    }

    // Introduce out-of-bounds write by shifting the index by +1
    scaleFactorsOut[idx + 1] = scaleFactor;  // Vulnerability injection
}
