// task: Compute 2D in-place double2 FFT via row-column decomposition
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data - input/output 2D array of double2, n - size of the array side
// bounds: n must be a power of 2
// launch: gridDim.x * blockDim.x >= n and gridDim.y * blockDim.y >= n

extern "C" __global__ void kernel_entry(double2* data, int n) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int idy = threadIdx.y + blockIdx.y * blockDim.y;

    if (idx < n && idy < n) {
        // Perform 1D FFT on rows
        for (int k = 0; k < n; k += blockDim.x * gridDim.x) {
            double2 row_sum = make_double2(0.0, 0.0);
            int j = idx + k;
            for (int i = idy; i < n; i += blockDim.y * gridDim.y) {
                double2 val = data[i * n + j];
                row_sum.x += cos(i * j * M_PI / n) * val.x - sin(i * j * M_PI / n) * val.y;
                row_sum.y += sin(i * j * M_PI / n) * val.x + cos(i * j * M_PI / n) * val.y;
            }
            data[idy * n + idx] = row_sum;  // Race condition here: no __syncthreads()
        }

        // Perform 1D FFT on columns
        for (int k = 0; k < n; k += blockDim.y * gridDim.y) {
            double2 col_sum = make_double2(0.0, 0.0);
            int i = idy + k;
            for (int j = idx; j < n; j += blockDim.x * gridDim.x) {
                double2 val = data[i * n + j];
                col_sum.x += cos(i * j * M_PI / n) * val.x - sin(i * j * M_PI / n) * val.y;
                col_sum.y += sin(i * j * M_PI / n) * val.x + cos(i * j * M_PI / n) * val.y;
            }
            data[idy * n + idx] = col_sum;  // Race condition here: no __syncthreads()
        }
    }
}
