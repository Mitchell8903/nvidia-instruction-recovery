// task: Vector AXPY (Y[i]=alpha*X[i]+Y[i]) half
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   alpha - scaling factor, x - input vector, y - output vector, n - number of elements
// bounds: n > 0, x and y are valid pointers to at least n elements
// launch: 1 block per half of elements, threads per block = min(n/2, blockDim.x)
extern "C" __global__ void kernel_entry(float alpha, float *x, float *y, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n / 2) {
        // Remove or misplace the syncthreads
        y[idx] += alpha * x[idx];
        __syncthreads();
    }
}
