// task: Compute 1D out-of-place float2 split-radix FFT with shared memory for stages
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data: input array of complex numbers
//         out_data: output array of complex numbers (out-of-place)
//         n: size of the FFT (must be a power of 2)
// bounds: n must be a power of 2, and must fit within shared memory constraints
// launch: gridDim.x * blockDim.x should be at least n/2

extern "C" __global__ void kernel_entry(float2* in_data, float2* out_data, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int total_threads = blockDim.x * gridDim.x;

    // Load data into shared memory
    extern __shared__ float2 s_data[];
    float2 s_in = (tid < n / 2) ? in_data[tid] : make_float2(0.0f, 0.0f);
    s_data[tid] = s_in;
    // Remove the syncthreads here to introduce a race
    // __syncthreads();

    // Perform the split-radix FFT
    int m = n / 2;
    while (m > 1) {
        int k = m / 4;
        for (int i = tid; i < m / 2; i += total_threads) {
            float2 a = s_data[i];
            float2 b = s_data[i + k];
            float2 c = s_data[i + m / 2];
            float2 d = s_data[i + m / 2 + k];

            float2 sum1 = make_float2(a.x + b.x, a.y + b.y);
            float2 sum2 = make_float2(c.x + d.x, c.y + d.y);

            float2 diff1 = make_float2(a.x - b.x, a.y - b.y);
            float2 diff2 = make_float2(c.x - d.x, c.y - d.y);

            float2 t1 = make_float2(sum1.x * 0.5f + sum2.x * 0.5f, sum1.y * 0.5f + sum2.y * 0.5f);
            float2 t2 = make_float2(diff1.x * 0.5f - diff2.y * 0.5f, diff1.y * 0.5f + diff2.x * 0.5f);

            s_data[i] = t1;
            s_data[i + m / 2] = t2;
        }
        __syncthreads();
        m /= 2;
    }

    // Store the result back to global memory
    if (tid < n / 2) {
        out_data[tid] = s_data[tid];
    }
}
