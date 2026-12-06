// task: Fused sum and sum-of-squares reduction for double array (for numerical stability)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   arr - input double array, n - size of array
// bounds: 0 <= n <= INT_MAX
// launch: grid-stride loop with dynamic shared memory

__device__ double sumAndSumOfSquares(double* arr, int n) {
    extern __shared__ double sdata[];
    double sum = 0.0;
    double sumOfSquares = 0.0;
    int tid = threadIdx.x;

    // Load data into shared memory
    if (tid < n) {
        double value = arr[tid];
        sum += value;
        sumOfSquares += value * value;
    }
    __syncthreads();

    // Perform reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sum += sdata[tid + s];
            sumOfSquares += sdata[tid + s] * sdata[tid + s];
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        sdata[0] = sum;
        sdata[1] = sumOfSquares;
    }
    __syncthreads();

    // Perform final reduction across blocks
    double finalSum = 0.0;
    double finalSumOfSquares = 0.0;
    if (blockIdx.x == 0) {
        for (int i = 0; i < blockDim.x && tid + i * blockDim.x < gridDim.x; ++i) {
            finalSum += sdata[i * blockDim.x];
            finalSumOfSquares += sdata[i * blockDim.x + 1];
        }
    }

    // Write result to global memory
    if (tid == 0) {
        arr[0] = finalSum;
        arr[2] = finalSumOfSquares; // Out-of-bounds write
    }
}

extern "C" __global__ void kernel_entry(double* arr, int n) {
    sumAndSumOfSquares(arr, n);
}
