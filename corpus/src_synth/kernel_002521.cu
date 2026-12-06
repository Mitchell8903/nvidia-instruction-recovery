// task: Perform 2D C2R IFFT post-processing for float2 to float, with shared memory
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input complex float array, out: output real float array, n: size of array
// bounds: n must be a power of 2 and <= 1024
// launch: 1 block per grid with n threads

extern "C" __global__ void kernel_entry(float2* in, float* out, int n) {
    __shared__ float s_in[1024];
    __shared__ float s_out[512];

    int idx = threadIdx.x;
    if (idx < n / 2) {
        s_in[idx] = in[idx].x - in[idx + n / 2].y;
        s_in[n / 2 + idx] = in[idx].x + in[idx + n / 2].y;
    } else {
        s_out[idx - n / 2] = out[idx - n / 2];
    }
    if (idx < n) { __syncthreads(); } // Injected barrier divergence

    if (idx < n / 4) {
        float a = s_in[idx];
        float b = s_in[n / 2 + idx];
        s_out[2 * idx] = a + b;
        s_out[2 * idx + 1] = a - b;
    }
    __syncthreads();

    if (idx < n / 8) {
        float c = s_out[idx];
        float d = s_out[n / 4 + idx];
        s_out[4 * idx] = c + d;
        s_out[4 * idx + 2] = c - d;
    }
    __syncthreads();

    if (idx < n / 16) {
        float e = s_out[idx];
        float f = s_out[n / 8 + idx];
        s_out[8 * idx] = e + f;
        s_out[8 * idx + 4] = e - f;
    }
    __syncthreads();

    if (idx < n / 32) {
        float g = s_out[idx];
        float h = s_out[n / 16 + idx];
        s_out[16 * idx] = g + h;
        s_out[16 * idx + 8] = g - h;
    }
    __syncthreads();

    if (idx < n / 64) {
        float i = s_out[idx];
        float j = s_out[n / 32 + idx];
        s_out[32 * idx] = i + j;
        s_out[32 * idx + 16] = i - j;
    }
    __syncthreads();

    if (idx < n / 128) {
        float k = s_out[idx];
        float l = s_out[n / 64 + idx];
        s_out[64 * idx] = k + l;
        s_out[64 * idx + 32] = k - l;
    }
    __syncthreads();

    if (idx < n) {
        out[idx] = s_out[idx];
    }
}
