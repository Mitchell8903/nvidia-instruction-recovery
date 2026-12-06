// task: Single-frame 512-point real-to-complex FFT (float) with explicit shared memory stages
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input signal of size N=512, out: output complex array of size N/2
// bounds: N is a power of 2 and at least 4
// launch: gridDim.x * blockDim.x >= N / 2

__device__ void fft_stage(float* shared_real, float* shared_imag, int N, int stride) {
    const int idx = threadIdx.x * stride;
    __shared__ float s_real[128];
    __shared__ float s_imag[128];

    s_real[threadIdx.x] = shared_real[idx];
    s_imag[threadIdx.x] = shared_imag[idx];
    __syncthreads();

    int size = N / 2;
    while (size > stride) {
        int half_size = size >> 1;
        if (idx < half_size) {
            float cos_angle = __cosf(-2.0f * M_PI * idx / N);
            float sin_angle = __sinf(-2.0f * M_PI * idx / N);

            float real = s_real[idx + half_size] * cos_angle - s_imag[idx + half_size] * sin_angle;
            float imag = s_real[idx + half_size] * sin_angle + s_imag[idx + half_size] * cos_angle;

            s_real[idx + half_size] = s_real[idx] - real;
            s_imag[idx + half_size] = s_imag[idx] - imag;
            s_real[idx] += real;
            s_imag[idx] += imag;
        }
        size >>= 1;
    }

    shared_real[idx] = s_real[threadIdx.x];
    shared_imag[idx] = s_imag[threadIdx.x];
}

extern "C" __global__ void kernel_entry(float* in, float* out) {
    const int N = 512;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N / 4) {
        __shared__ float shared_real[128];
        __shared__ float shared_imag[128];

        shared_real[threadIdx.x] = in[idx * 2];
        shared_imag[threadIdx.x] = in[idx * 2 + 1];
        __syncthreads();

        for (int stride = 1; stride < N / 4; stride <<= 1) {
            fft_stage(shared_real, shared_imag, N, stride);
        }

        out[idx * 2] = shared_real[threadIdx.x];
        out[idx * 2 + 1] = shared_imag[threadIdx.x];
    }
}
