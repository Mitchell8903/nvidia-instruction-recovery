// task: Float 1D Karhunen-Loeve Transform (KLT) basis projection
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: input 1D array of floats, n: size of the input array, klt_basis: KLT basis matrix, output: output 1D array for projections
// bounds: data and klt_basis must be allocated and accessible; n and klt_basis dimensions match
// launch: gridDim.x * blockDim.x >= n; blockSize should fit within shared memory constraints

__device__ float dot_product(float* a, float* b, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* data, int n, float* klt_basis, float* output) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index < n) {
        float projection = 0.0f;
        for (int i = 0; i < n; ++i) { // Removed __syncthreads() here
            projection += dot_product(&data[index], &klt_basis[i * n], n);
        }
        output[index] = projection;
    }
}
