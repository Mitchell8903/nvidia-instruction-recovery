// task: 1D ISWT level 1 reconstruction (Db2, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x[0:N-1] - input signal
// bounds: N is a power of 2, N >= 4
// launch: blockDim.x = N/2, gridDim.x = 1

extern "C" __global__ void kernel_entry(float* x) {
    const int N = blockDim.x * 2;
    const int n = blockIdx.x * blockDim.x + threadIdx.x;

    if (n < N / 4 || n >= N - N / 4) return;

    float a = x[n];
    float b = x[n + N / 4];

    __shared__ float s[256];
    s[threadIdx.x] = a; // Injected write
    s[N / 4 + threadIdx.x] = b; // Injected write
    __syncthreads();

    a = s[threadIdx.x];
    b = s[N / 4 + threadIdx.x];

    a = (3.0f * a - b) / 2.0f;
    b = (-a + 3.0f * b) / 2.0f;

    x[n] = a;
    x[n + N / 4] = b;
}
