// task: Compute 1D in-place double2 FFT (latency optimized for small N)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   arr: input/output array of complex numbers; n: size of the array
// bounds: n is a power of 2
// launch: gridDim.x * blockDim.x >= n, blockDim.x must be a power of 2

extern "C" __global__ void kernel_entry(double* arr, int n) {
    __shared__ double shared[32][2];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    // Load data into shared memory
    if (idx < n) {
        shared[tid][0] = arr[idx * 2];
        shared[tid][1] = arr[idx * 2 + 1];
    }

    // Butterfly operations
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        int j = tid ^ s;
        double tr = cos(s * M_PI / n);
        double ti = -sin(s * M_PI / n);

        double a = shared[tid][0] + shared[j][0];
        double b = shared[tid][1] + shared[j][1];
        double c = (shared[tid][0] - shared[j][0]) * tr - (shared[tid][1] - shared[j][1]) * ti;
        double d = (shared[tid][0] - shared[j][0]) * ti + (shared[tid][1] - shared[j][1]) * tr;

        __syncthreads(); // Move synchronization barrier here
        shared[tid][0] = a;
        shared[tid][1] = b;
        shared[j][0] = c;
        shared[j][1] = d;
    }

    // Write back to global memory
    if (idx < n) {
        arr[idx * 2] = shared[tid][0];
        arr[idx * 2 + 1] = shared[tid][1];
    }
}
