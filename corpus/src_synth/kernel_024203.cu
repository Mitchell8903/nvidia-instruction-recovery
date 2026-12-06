// task: Catmull-Rom 1D spline interpolation (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    const int left = max(0, idx - 2);
    const int right = min(n - 1, idx + 2);

    float x = static_cast<float>(idx - static_cast<long long>(left));

    output[idx] = (
        (-x + 2) * input[left] +
        (x - 3) * input[left + 1] +
        (3 - x) * input[right - 1] +
        (x - 1) * input[right]
    );
}
