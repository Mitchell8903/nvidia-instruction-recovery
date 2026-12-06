// task: Sum pooling over a 1D sequence of float embeddings, accumulate to double
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: pointer to input array of floats, output: pointer to output array of doubles, size: number of elements in the array
// bounds: size > 0
// launch: grid stride loop with shared memory for reduction

extern "C" __global__ void kernel_entry(float* input, double* output, int size) {
    extern __shared__ float s_data[];

    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    long long i = tid;

    // Initialize shared memory
    if (i < size) {
        s_data[threadIdx.x] = static_cast<double>(input[i]);
    } else {
        s_data[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    // Grid-stride reduction to shared memory
    for (long long s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && threadIdx.x + s < blockDim.x) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (tid == 0) {
        output[blockIdx.x] = static_cast<double>(s_data[0]);
    }
}
