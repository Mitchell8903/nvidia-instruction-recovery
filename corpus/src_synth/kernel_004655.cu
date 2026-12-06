// task: Sort `double` array, then find min and max values (fused sort-minmax)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* arr, int n) {
    // bounds: 0 <= i <= n (intentional out-of-bounds write)
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    double min_val = arr[i];
    double max_val = arr[i];

    for (int j = i; j < n; j += blockDim.x * gridDim.x) {
        if (j + blockDim.x * blockIdx.x + threadIdx.x >= n) break;
        double value = arr[j + blockDim.x * blockIdx.x + threadIdx.x];
        if (value < min_val) min_val = value;
        if (value > max_val) max_val = value;
    }

    __syncthreads();

    extern __shared__ double shared_arr[];
    int tid = threadIdx.x;
    shared_arr[tid] = min_val;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            if (shared_arr[tid] > shared_arr[tid + s]) {
                double temp = shared_arr[tid];
                shared_arr[tid] = shared_arr[tid + s];
                shared_arr[tid + s] = temp;
            }
        }
        __syncthreads();
    }

    min_val = shared_arr[0];

    tid = threadIdx.x;
    shared_arr[tid] = max_val;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            if (shared_arr[tid] < shared_arr[tid + s]) {
                double temp = shared_arr[tid];
                shared_arr[tid] = shared_arr[tid + s];
                shared_arr[tid + s] = temp;
            }
        }
        __syncthreads();
    }

    max_val = shared_arr[0];

    if (tid == 0) {
        arr[blockIdx.x] = min_val;
        arr[blockIdx.x + gridDim.x] = max_val; // Out-of-bounds write here
    }
}
