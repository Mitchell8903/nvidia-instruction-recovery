// task: Vector Tanh activation (B[i]=tanh(A[i])) float
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input vector of floats, B - output vector of floats
// bounds: none
// launch: [1][N] or any multiple thereof, where N is the size of the vectors

__device__ float tanh_device(float x) {
    float exp_x = expf(x);
    float exp_neg_x = 1.0f / exp_x;
    return (exp_x - exp_neg_x) / (exp_x + exp_neg_x);
}

extern "C" __global__ void kernel_entry(const float* A, float* B, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        // Remove the syncthreads() barrier to introduce a WAR race
        // B[idx] = tanh_device(A[idx]);
        __syncthreads(); // Add this barrier here instead
        B[idx] = tanh_device(A[idx]);
    }
}
