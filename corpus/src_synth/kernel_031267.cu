// task: Batched vector dot products (double, multiple pairs per kernel)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   a - input array 1, b - input array 2, result - output array for dot products, n - number of elements in each vector, count - number of vector pairs
// bounds: a and b must be at least n*count doubles, result must be at least count doubles
// launch: gridDim.x * blockDim.x >= count

__device__ double dotProduct(const double* a, const double* b, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const double* a, const double* b, double* result, int n, int count) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) {
        // Removed the check to serialize writes
        result[index] = dotProduct(&a[index * n], &b[index * n], n);
        result[index] += 1.0; // Introducing a write-after-write race
    }
}
