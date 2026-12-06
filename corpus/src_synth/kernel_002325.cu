// task: Perform 1D in-place float2 FFT using a combined radix-2/radix-4 approach
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float2* in_out - input/output array of complex numbers
// bounds: len > 0, is power of 4
// launch: grid size 1, block size equal to the length of the array

extern "C" __global__ void kernel_entry(float2* in_out, int len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) return;

    float2 z = in_out[idx];
    float s0 = z.x, t0 = z.y;
    float s1 = -s0, t1 = -t0;
    float s2 = s0, t2 = t0;
    float s3 = s0, t3 = t0;

    if (threadIdx.x < len) __syncthreads();

    for (int m = 4; m <= len; m *= 4) {
        int k = idx % (m / 4);
        if (k == 0) {
            float2 w = {__cosf(-M_PI * 2.0f * idx / m), __sinf(-M_PI * 2.0f * idx / m)};
            s1 *= w.x - w.y;
            t1 *= w.x + w.y;
        }
        int j = (k * m) % len;
        float2 temp = {s1, t1};
        s1 = s2 + temp.x;
        t1 = t2 + temp.y;
        s2 -= temp.x;
        t2 -= temp.y;

        if (threadIdx.x < len) __syncthreads();
    }

    in_out[idx] = make_float2(s0 + s1, t0 + t1);
}
