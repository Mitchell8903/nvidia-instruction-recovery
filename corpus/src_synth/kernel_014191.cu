// task: Batched 1D forward Haar DWT for multiple float signals
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data - pointer to input data array (float)
//         output_data - pointer to output data array (float)
//         n - number of elements in each signal (must be power of 2)
// bounds: n must be a power of 2, input_data and output_data must be at least n floats
// launch: gridDim.x = (n / blockDim.x) * numSignals; blockDim.x = min(n, maxThreadsPerBlock)

__device__ float haardwt(float x0, float x1) {
    return (x0 + x1) / sqrt(2.0f);
}

__device__ float haardwtinv(float y0, float y1) {
    return (y0 - y1) * sqrt(2.0f);
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int n, int numSignals) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * numSignals) return;

    for (int s = 0; s < numSignals; ++s) {
        long long signalIdx = s * n;
        float* x = &input_data[s * n];
        float* y = &output_data[s * n];

        for (long long i = idx; i <= n; i += blockDim.x * gridDim.x) { // Out-of-bounds write: change "<" to "<="
            if ((i & (i + 1)) == 0) {
                y[i] = haardwt(x[i], x[i + 1]);
                y[i + 1] = haardwtinv(x[i], x[i + 1]);
            } else {
                long long parentIdx = i & ~(2 * (i & -i));
                float a = haardwt(y[parentIdx], y[parentIdx + 1]);
                float b = haardwtinv(y[parentIdx], y[parentIdx + 1]);
                y[i] = a;
                y[i + 1] = b;
            }
        }
    }
}
