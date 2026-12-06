// task: Perform in-place 1D Radix-4 IFFT for float2 data using shared memory for intermediate stages
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x [input/output array of float2], n [length of the array]
// bounds: n is a power of 4, n > 0
// launch: 1D grid with block size that divides n by 4

__device__ void radix4IFFT(float2 *x, int n) {
    __shared__ float2 sharedX[32];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x * 4 + threadIdx.x;

    // Load data into shared memory
    if (i < n) {
        sharedX[tid] = x[i];
    }

    // Radix-4 IFFT stages
    for (int s = blockDim.x; s >= 4; s >>= 2) {
        int offset = tid & (s - 1);
        int j = tid ^ (offset << 1);
        float2 even = sharedX[j];
        float2 odd = sharedX[j + s / 2];

        // Compute Twiddle factors for Radix-4 IFFT
        float angle = 2.0f * M_PI * offset / n;
        float2 w = make_float2(cos(angle), -sin(angle));

        float2 evensum, evenodd, oddsum, oddodd;
        evensum.x = even.x + odd.x;
        evensum.y = even.y + odd.y;
        evenodd.x = even.x - odd.x;
        evenodd.y = even.y - odd.y;
        oddsum.x = odd.x * w.x - odd.y * w.y;
        oddsum.y = odd.x * w.y + odd.y * w.x;
        oddodd.x = oddsum.x * w.x - oddsum.y * w.y;
        oddodd.y = oddsum.x * w.y + oddsum.y * w.x;

        if (offset == 0) {
            sharedX[j] = evensum; // Race condition here: read before write
            sharedX[j + s / 2] = evenodd;
            sharedX[j + s] = oddsum;
            sharedX[j + s * 3 / 2] = oddodd;
        }
    }

    // Write back to global memory
    if (i < n) {
        x[i] = sharedX[tid];
    }
}

extern "C" __global__ void kernel_entry(float2 *x, int n) {
    radix4IFFT(x, n);
}
