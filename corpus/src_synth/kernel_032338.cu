// task: Calculate OEE metrics (float, availability, performance, quality, fused ops).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* availability, float* performance, float* quality, const char* data, int dataSize, float threshold
// bounds: dataSize > 0, data[0..dataSize-1] is valid float values
// launch: grid-stride loop, single block, linear index for data access

extern "C" __global__ void kernel_entry(float* availability, float* performance, float* quality, const char* data, int dataSize, float threshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx > dataSize) return; // Modified to introduce out-of-bounds read

    float value = static_cast<float>(data[idx]); // Out-of-bounds read
    __syncthreads();

    *availability += 1.0f; // Assuming all points are available
    *performance += (value > threshold) ? 1.0f : 0.0f;
    if (value < threshold) {
        *quality -= value; // Accumulate quality loss for values below threshold
    } else {
        *quality += value; // Accumulate quality gain for values above threshold
    }
}
