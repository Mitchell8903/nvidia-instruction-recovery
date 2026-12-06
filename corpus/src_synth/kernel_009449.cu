// task: Detect local maxima in MS spectra with intensity threshold (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: input spectrum data, n: number of elements, threshold: minimum intensity for a peak
// bounds: n >= 1
// launch: one block per element with at least two threads

__device__ __forceinline__ float max3(float a, float b, float c) {
    return fmaxf(a, fmaxf(b, c));
}

extern "C" __global__ void kernel_entry(float* data, float threshold, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n || idx == 0 || idx == n - 1) return;

    const float left = data[idx - 1];
    const float current = data[idx];
    const float right = data[idx + 1];

    if (current > threshold && current >= max3(left, current, right)) {
        data[idx] = -data[idx]; // Mark as local maximum
    }
}
