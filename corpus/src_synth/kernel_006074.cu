// task: Batched inverse NTT for polynomial of degree N=256, using __syncwarp for synchronization.
// injection_type: raw_data_race

// args:   data - input/output array of complex numbers in NTT form
// bounds: data must be aligned to 32 bytes per thread block and contain at least 256 complex numbers
// launch: grid size should match number of blocks, block size should be 256 threads

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data) {
    const int N = 256;
    const int tid = threadIdx.x;

    // Load input
    float real = data[tid * 2];
    float imag = data[tid * 2 + 1];

    // Initialize shared memory
    __shared__ float s_real[N];
    __shared__ float s_imag[N];

    s_real[tid] = real;
    s_imag[tid] = imag;

    // Perform inverse NTT using butterfly operations and __syncwarp for synchronization
    for (int m = 1; m < N; m *= 2) {
        int mr = m * 2;
        float w_re = 1.0f;
        float w_im = 0.0f;

        for (int k = 0; k < m; k++) {
            for (int j = tid; j < N; j += mr) {
                int i0 = j + k;
                int i1 = i0 + m;

                // Compute butterfly
                float t_re = s_real[i1] * w_re - s_imag[i1] * w_im;
                float t_im = s_real[i1] * w_im + s_imag[i1] * w_re;

                s_real[i1] = s_real[i0] - t_re;
                s_imag[i1] = s_imag[i0] - t_im;
                s_real[i0] += t_re;
                s_imag[i0] += t_im;
            }

            // Update twiddle factors
            float u_re = w_re * 0.5f - w_im * 0.8660254037844386f;
            float u_im = w_re * 0.8660254037844386f + w_im * 0.5f;

            w_re = u_re;
            w_im = u_im;
        }
    }

    // Store output
    data[tid * 2] = s_real[tid];
    data[tid * 2 + 1] = s_imag[tid];
}
