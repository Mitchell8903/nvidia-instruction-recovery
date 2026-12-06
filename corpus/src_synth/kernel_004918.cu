// task: Interpolation search `float` array for exact match
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, const int N, const float target) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    int left = 0, right = N - 1;
    while (left <= right) {
        long long pos = left + ((target - input[left]) / (input[right] - input[left])) * (right - left);
        if (pos < 0 || pos >= N) break; // Bounds check

        __syncthreads(); // Ensure all threads have seen the bounds check
        if (input[pos] == target) {
            output[idx] = pos; // WAW race here: multiple threads can write to output[idx]
            return;
        } else if (input[pos] < target) {
            left = pos + 1;
        } else {
            right = pos - 1;
        }
    }

    output[idx] = -1; // Target not found
}
