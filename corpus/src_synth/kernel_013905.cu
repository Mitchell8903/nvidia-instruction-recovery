// task: Float 1D Chirp Z-transform (CZT)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x[] - input signal, N - number of elements, w - chirp factor, a - start value, b - end value
// bounds: N > 0, valid w, a, b values
// launch: (N + 255) / 256, 1

__device__ float czt(float x[], int N, float w, float a, float b) {
    if (threadIdx.x < N) {
        int k = blockIdx.x * blockDim.x + threadIdx.x;
        float ak = a * pow(w, k);
        float bk = b * pow(w, N - 1 - k);
        return x[k] * ak / bk; // Original line
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* x, int N, float w, float a, float b) {
    float result = czt(x, N, w, a, b);
    if (threadIdx.x == 0) {
        *x = result; // Original line
    }
}
