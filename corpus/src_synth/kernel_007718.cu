// task: Compute viscosity and store intermediate kernel Laplacians in shared memory (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x[]: input array of floats
// bounds: 0 <= i < N, where N is the size of the array
// launch: grid-stride loop over elements in x

__device__ float laplacian(float x[], int i, int N) {
    float sum = 0.0f;
    if (i > 0 && i < N - 1) {
        sum += x[i + 1];
        sum += x[i - 1];
        sum -= 2 * x[i];
    }
    return sum / N;
}

extern "C" __global__ void kernel_entry(float* x, float* output, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    extern __shared__ float shared_laplacian[];

    // Compute Laplacian and store in shared memory
    shared_laplacian[threadIdx.x] = laplacian(x, i, N);

    // Remove the synchronization barrier to introduce WAR race
    // __syncthreads();

    // Copy result back to global memory
    output[i] = shared_laplacian[threadIdx.x];
}
