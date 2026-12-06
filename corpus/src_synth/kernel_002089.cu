// task: Compute 1D batched R2C float FFT with Hermitian packed output format
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x: input real array of size n * batch_size, 
//         y: output complex array of size (n/2+1) * batch_size (Hermitian packed)
// bounds: n must be a power of 2, batch_size is positive
// launch: grid size should be (batch_size,), block size should be (n,)
extern "C" __global__ void kernel_entry(float* x, float2* y, int n, int batch_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * batch_size) return;

    const int batch_idx = idx / n;
    const int local_idx = idx % n;

    // Initialize shared memory
    __shared__ float x_shared[256];
    x_shared[threadIdx.x] = x[idx];
    __syncthreads();

    // Perform FFT on the batch
    for (int s = 1; s < n; s *= 2) {
        const int j = idx ^ s;
        if (j > idx) {
            float temp = x_shared[j] * cos(2 * M_PI * local_idx * s / n);
            float t2 = x_shared[j] * sin(2 * M_PI * local_idx * s / n);
            x_shared[j] = x_shared[idx] - temp;
            x_shared[idx] += temp;
            float2 y_out = make_float2(x_shared[idx], x_shared[idx + 1]);
            if (s <= n / 4) {
                y[batch_idx * (n / 2 + 1) + s].x += y_out.x; // oob write
                y[batch_idx * (n / 2 + 1) + s].y += y_out.y; // oob write
            }
        }
    }

    __syncthreads();
}
