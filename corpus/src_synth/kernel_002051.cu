// task: Compute 1D batched in-place double2 radix-4 FFT
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: Pointer to the input data (double2*), n: Number of elements (int), stride: Stride between batches (int)
// bounds: n is a power of 4, stride >= 1
// launch: gridDim.x * blockDim.x = n / 4

__device__ double2 complex_add(double2 a, double2 b) {
    return make_double2(a.x + b.x, a.y + b.y);
}

__device__ double2 complex_subtract(double2 a, double2 b) {
    return make_double2(a.x - b.x, a.y - b.y);
}

__device__ double2 complex_multiply(double2 a, double2 b) {
    return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

extern "C" __global__ void kernel_entry(double2* input, int n, int stride) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int idx = bid * stride + tid;

    // Ensure bounds are checked
    if (idx >= n / 4) return;

    int m = 1;
    while (m < n / 4) {
        double2 w = make_double2(cos(-2.0 * M_PI / (4 * m)), sin(-2.0 * M_PI / (4 * m)));
        for (int k = 0; k < m; ++k) {
            int i1 = idx + k;
            int i2 = i1 + m;

            double2 t1 = complex_add(input[i1], input[i2]);
            double2 t2 = complex_subtract(input[i1], input[i2]);

            input[i1] = t1; // Removed __syncthreads() here
            input[i2] = complex_multiply(t2, w);
        }
        m *= 4;
    }

    __syncthreads();
}
