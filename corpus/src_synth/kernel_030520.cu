// task: CEM compute eigenvalues for modal analysis (complex float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data - input matrix (complex float), n - size of the matrix
// bounds: n > 0, data is properly aligned for complex floats
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float2* data, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Example operation: compute trace of the matrix
        float trace_real = 0.0f, trace_imag = 0.0f;
        for (int j = 0; j < n; ++j) {
            trace_real += data[idx * n + j].x;
            trace_imag += data[idx * n + j].y;
        }
        // Store the result in a shared memory or output it directly
        __shared__ float2 shared_result[1];
        shared_result[0] = make_float2(trace_real, trace_imag);
        __syncthreads();
        if (threadIdx.x == 0) {
            data[idx].x = shared_result[0].x;
            data[idx].y = shared_result[0].y;
        }
    }
}
