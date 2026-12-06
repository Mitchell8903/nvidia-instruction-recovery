// task: Apply pre-emphasis filter to float audio frame (y[n]=x[n]-alpha*x[n-1])
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x[0:N-1]: input audio frame, alpha: pre-emphasis coefficient
// bounds: 0 <= n < N
// launch: N threads in a single block

extern "C" __global__ void kernel_entry(float *x, float alpha, int N) {
    long long n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= 0 && n < N) {
        if (n == 0) {
            x[n] = x[n];
        } else {
            x[n] = x[n] - alpha * x[n]; // Out-of-bounds read here
        }
    }
}
