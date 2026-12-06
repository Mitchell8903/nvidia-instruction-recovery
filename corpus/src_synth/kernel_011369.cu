// task: Sum reduction of elements in a float array at odd indices
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_ptr (float*): Pointer to the input array
// bounds: input_size (int): Size of the input array, must be positive
// launch: gridDim.x * blockDim.x >= input_size / 2

extern "C" __global__ void kernel_entry(float* input_ptr, int input_size) {
    __shared__ float s_data[256];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < input_size / 2 && (idx * 2 + 1) < input_size) {
        s_data[threadIdx.x] = input_ptr[idx * 2 + 1];
    } else {
        s_data[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Inject WAW data race by removing the atomicAdd and directly writing to input_ptr
    input_ptr[0] = s_data[0];  // Multiple threads will write here, causing a WAW race
}
