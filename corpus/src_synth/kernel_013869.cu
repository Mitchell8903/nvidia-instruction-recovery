// task: Float 1D Complex FFT (in-place, Cooley-Tukey, global memory access)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: Input complex array of floats, out: Output complex array of floats, n: Size of the input array
// bounds: n must be a power of 2
// launch: grid stride loop

extern "C" __global__ void kernel_entry(float* in, float* out, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gid = blockDim.x * bid + tid;

    if (gid >= n) return;

    // Perform the FFT
    float x_re = in[gid];
    float x_im = 0.0f;

    __shared__ float s_in[512];
    s_in[tid] = x_re;
    __syncthreads();

    for (int s = 1; s < n; s *= 2) {
        if (tid % (2 * s) == 0) {
            int i = tid + s;
            float y_re = s_in[i];
            float y_im = 0.0f;

            __syncthreads();

            float c = -2.0f * M_PI * (float)(tid / s) / n;
            float t_re = cos(c);
            float t_im = sin(c);

            x_re = x_re + t_re * y_re - t_im * y_im;
            x_im = x_im + t_re * y_im + t_im * y_re;

            __syncthreads();
        }
    }

    out[gid] = x_re;
}
