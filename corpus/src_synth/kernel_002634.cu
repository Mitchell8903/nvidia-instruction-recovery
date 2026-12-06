// task: Perform 1D IFFT for float2, explicitly managing write-combining buffer usage
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int N) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gsize = blockDim.x;

    // Local memory buffer for write-combining
    __shared__ float2 s_data[1024];

    // Load data into shared memory
    if (tid < N) {
        s_data[tid] = *reinterpret_cast<float2*>(input + tid);
    }
    __syncthreads();

    // Perform IFFT (simplified version for demonstration)
    int stride = 1;
    while (stride < N) {
        int offset = bid * gsize * stride * 2;
        if ((tid & (stride * 2 - 1)) == 0) {
            float2 a = s_data[tid]; // Remove bounds guard
            float2 b = s_data[tid + stride];
            s_data[tid] = make_float2(a.x + b.x, a.y + b.y);
            s_data[tid + stride] = make_float2(a.x - b.x, a.y - b.y);
        }
        stride *= 2;
        __syncthreads();
    }

    // Write result back to global memory
    if (tid < N) {
        *reinterpret_cast<float2*>(output + tid) = s_data[tid];
    }
}
