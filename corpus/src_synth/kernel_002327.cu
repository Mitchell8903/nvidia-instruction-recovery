// task: Compute 1D batched R2C float FFT with pre-allocated intermediate buffers
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: float pointer to real part of input data, output: float pointer to complex part of output data, size: int size of the batch and length of each FFT, workspace: float pointer to intermediate buffer
// bounds: input and output have same size, workspace has size at least 2 * size
// launch: gridDim.x = (size + 1023) / 1024, blockDim.x = min(size, 1024)
extern "C" __global__ void kernel_entry(float* input, float* output, int size, float* workspace) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Copy input to workspace
    workspace[2 * idx] = input[idx];
    workspace[2 * idx + 1] = 0.0f; // Imaginary part is zero

    __syncthreads();

    // Perform FFT on the data in workspace
    int n = size;
    while (n > 1) {
        const float w_re = cos(2 * M_PI / n);
        const float w_im = -sin(2 * M_PI / n);

        for (int i = idx; i < n / 2; i += blockDim.x * gridDim.x) {
            long long a_idx = 2 * (i + n / 2);
            long long b_idx = 2 * i;

            const float a_re = workspace[a_idx];
            const float a_im = workspace[a_idx + 1];

            const float b_re = workspace[b_idx];
            const float b_im = workspace[b_idx + 1];

            const float re = (a_re + b_re) / 2.0f - w_re * ((a_re - b_re) / 2.0f);
            const float im = (a_im + b_im) / 2.0f + w_im * ((a_im - b_im) / 2.0f);

            workspace[a_idx] = re;
            workspace[a_idx + 1] = im;

            workspace[b_idx] = a_re - re;
            workspace[b_idx + 1] = a_im - im;
        }

        if (threadIdx.x < n / 2) {
            __syncthreads();
        }

        n /= 2;
    }

    __syncthreads();

    // Copy result back to output
    output[idx] = workspace[2 * idx];
}
