// task: General: Compute dot product of a float vector and a double vector
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   v1 - pointer to the first float vector
//         v2 - pointer to the second double vector
//         n  - length of both vectors
// bounds: n > 0, valid pointers
// launch: any positive grid/block size

__device__ double dot_product(float* v1, double* v2, int n) {
    double sum = 0.0;
    for (int i = threadIdx.x; i <= n; i += blockDim.x) { // Change to i <= n
        if (i < n) {
            sum += static_cast<double>(v1[i]) * v2[i];
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* v1, double* v2, int* result, int n) {
    if (threadIdx.x < gridDim.x * blockDim.x) {
        double partial_sum = dot_product(v1, v2, n);
        result[0] += static_cast<int>(partial_sum);
    }
}
