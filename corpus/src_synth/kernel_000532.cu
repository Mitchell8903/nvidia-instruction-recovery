// task: COO SpMV for float with shared memory cache for x, atomic y update
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: input sparse matrix values (float)
//         row:  input sparse matrix row indices (int)
//         col:  input sparse matrix column indices (int)
//         x:    input vector (float)
//         y:    output vector (float), updated atomically
// bounds: |data| == |row| == |col|, length of x and y is n
// launch: threads per block = min(256, ceil(n/2)), blocks per grid = ceil(n / (2 * threads per block))
extern "C" __global__ void kernel_entry(const float* data, const int* row, const int* col, const float* x, float* y) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = 2 * blockDim.x;

    __shared__ float shared_x[128];

    if (idx < n) {
        shared_x[threadIdx.x] = x[idx];
        __syncthreads();
    } else {
        shared_x[threadIdx.x] = 0.0f;
    }

    float sum = 0.0f;

    for (int i = row[idx]; i < row[idx + 1]; ++i) {
        if (col[i] < n) {
            sum += data[i] * shared_x[col[i]];
        }
    }

    __syncthreads();

    if (idx < n) {
        // Injected non-atomic write instead of atomicAdd
        y[idx] = sum;
    }
}
