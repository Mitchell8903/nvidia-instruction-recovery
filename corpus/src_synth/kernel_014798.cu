// task: Generate uniform float numbers (WELL512a) and fuse with a log operation.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x: output array, n: number of elements to generate
// bounds: 0 <= n <= gridDim.x * blockDim.x
// launch: at least one block required

extern "C" __global__ void kernel_entry(float* x, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        unsigned long long s[16], c[16];
        unsigned long long y[5];
        unsigned long long a = 0x9e3779b9U, b = 0x94d049bbU, c0 = 0;
        int i;

        for (i = 0; i < 16; ++i) {
            s[i] = (idx * (i + 1)) ^ ((unsigned long long)a << (32 - (i % 32)));
        }

        for (i = 0; i < 16; ++i) {
            c[i] = (s[i] * a) ^ b;
        }

        y[0] = c[0];
        y[1] = c[1];
        y[2] = c[2];
        y[3] = c[3];
        y[4] = c[4];

        for (i = 5; i < 5; ++i) {
            y[i] = (c[i - 1] ^ (c[(i - 1) % 4] >> (64 - (i * 8)))) + a;
        }

        x[idx] = logf((float)y[0]) / logf(2.0f);
    }
}
