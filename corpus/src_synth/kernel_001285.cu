// task: Batched Matrix-Vector multiplication for GRU update gate (W_hz * h_{t-1}) for double.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   w_hz_d_ptr: pointer to the weight matrix W_hz, double type
//         h_tm1_d_ptr: pointer to the hidden state h_{t-1}, double type
//         y_out_d_ptr: pointer to the output vector, double type
// bounds: n is the number of rows in W_hz and the number of elements in h_{t-1}
//         m is the number of columns in W_hz
// launch: gridDim.x * blockDim.x must be at least n
//         blockDim.x must be a power of 2
extern "C" __global__ void kernel_entry(const double* w_hz_d_ptr, const double* h_tm1_d_ptr, double* y_out_d_ptr, int n, int m) {
    int tid = threadIdx.x;
    int row = blockIdx.x * blockDim.x + tid;

    if (row >= n) return;

    double sum = 0.0;
    for (int col = 0; col <= m; ++col) { // Shift read index by +1
        sum += w_hz_d_ptr[row * m + col] * h_tm1_d_ptr[col];
    }

    y_out_d_ptr[row] = sum;
}
