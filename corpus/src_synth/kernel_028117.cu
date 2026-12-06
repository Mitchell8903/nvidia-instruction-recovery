// task: Apply a simple digital flanger effect with `double` precision (in-place)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: pointer to input array of double values, n: number of elements in the array, delay: maximum delay in samples, feedback: feedback factor
// bounds: 0 <= n, 0 <= delay < n, -1 <= feedback <= 1
// launch: grid stride loop, bounds checked within kernel

__device__ double apply_flanger(double input[], int index, long long delay, double feedback) {
    if (index >= delay) {
        return input[index] + input[index - delay] * feedback;
    } else {
        return input[index];
    }
}

extern "C" __global__ void kernel_entry(double *input, int n, long long delay, double feedback) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double result = apply_flanger(input, idx, delay, feedback);
    input[idx] = result;
}
