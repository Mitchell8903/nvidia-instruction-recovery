// task: Employed bee phase: generate neighbor food sources (V[i]=X[i]+phi*(X[i]-X[k]))
// injection_type: safe

#include <cuda_runtime.h>

// args:   V - output array, X - input array, phi - scaling factor, k - index of another solution, N - size of arrays
// bounds: 0 <= i, k < N; phi >= 0
// launch: grid stride loop

__device__ void clamp_to_range(float &value, float min_val, float max_val) {
    if (value < min_val) value = min_val;
    else if (value > max_val) value = max_val;
}

extern "C" __global__ void kernel_entry(float *V, const float *X, float phi, int k, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= N) return;

    V[i] = X[i] + phi * (X[i] - X[k]);

    // Clamp to a reasonable range to avoid overflow/underflow
    clamp_to_range(V[i], -1.0e38f, 1.0e38f);
}
