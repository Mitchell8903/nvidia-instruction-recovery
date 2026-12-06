// task: Calculate `double` precision `a_div` term for DFSPH
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   a: double pointer to array of values, n: int number of elements
// bounds: 0 <= i < n
// launch: grid-stride loop, block size 256

__device__ double distance(double* a, int i) {
    return sqrt(a[i] * a[i]);
}

extern "C" __global__ void kernel_entry(double* a, int* b, double* result, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double sum = 0.0;
    for (long long i = idx; i < n; i += gridDim.x * blockDim.x) {
        double d = distance(a, i);
        if (d > 0.0) {
            sum += b[i] / d; // Race condition introduced here
        }
    }

    atomicAdd(result + blockIdx.x, sum);
}
