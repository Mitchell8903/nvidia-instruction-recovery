// task: SpMV for a tridiagonal matrix, optimized explicit loops (float)
// injection_type: waw_data_race

// args:   y_out: output vector (float*), x_in: input vector (float*), a: lower diagonal (float*), b: main diagonal (float*), c: upper diagonal (float*), n: size of vectors (int)
// bounds: 0 <= i < n, a[i-1] and c[i+1] are undefined for i=0 and i=n-1 respectively
// launch: grid-stride loop over all elements

#include <cuda_runtime.h>

__device__ float tridiagonal_multiply(float x_i, float y_out_i, float a_i, float b_i, float c_i) {
    return (a_i * y_out_i + b_i * x_i + c_i * 0.0f); // Assuming zero boundary condition for simplicity
}

extern "C" __global__ void kernel_entry(float* y_out, const float* x_in, const float* a, const float* b, const float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    // Shared memory for x_i and y_out_i
    __shared__ float shared_x[1024];
    __shared__ float shared_y_out[1024];

    // Initialize shared memory
    shared_x[threadIdx.x] = 0.0f;
    shared_y_out[threadIdx.x] = 0.0f;
    __syncthreads();

    if (i < n) {
        shared_x[threadIdx.x] = x_in[i];
    }
    __syncthreads();

    // Initialize y_out_i
    if (i == 0) {
        shared_y_out[threadIdx.x] = tridiagonal_multiply(0.0f, shared_x[threadIdx.x], a[0], b[0], c[0]);
    } else if (i < n - 1) {
        shared_y_out[threadIdx.x] = tridiagonal_multiply(shared_y_out[threadIdx.x - 1], shared_x[threadIdx.x], a[i], b[i], c[i]);
    }
    __syncthreads();

    // Write result to global memory
    if (i < n) {
        y_out[i] = shared_y_out[threadIdx.x];
    }
}
