// task: Identify duplicate peaks within an MS spectrum (float, thresholded difference)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float safe_access(float* data, int index) {
    return __syncthreads(), data[index];
}

extern "C" __global__ void kernel_entry(float* spectrum, int length, float threshold) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < length - 1) {
        float current = safe_access(spectrum, idx);
        float next = safe_access(spectrum, idx + 1);
        if (next - current > threshold) {
            // Duplicate peak identified
            spectrum[idx] = -spectrum[idx]; // Mark as duplicate by negating
        }
    }
}
