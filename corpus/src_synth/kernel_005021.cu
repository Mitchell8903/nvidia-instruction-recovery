// task: Range search `float` array within a thread block using shared memory
// injection_type: safe

#include <cuda_runtime.h>

// args:   arr[0]: input float array, arr[1]: output boolean array indicating elements in range, arr[2]: lower bound, arr[3]: upper bound
// bounds: arr[0] is of size N, where N is a positive integer. arr[1] is of size N and initialized to false.
// launch: Grid stride loop with 1D block size and grid stride equal to blockDim.x

extern "C" __global__ void kernel_entry(float* input, bool* output, float lower_bound, float upper_bound) {
    int tid = threadIdx.x;
    long long i = static_cast<long long>(tid);

    // Load data into shared memory
    extern __shared__ float s_data[];
    if (i < blockDim.x && i < *reinterpret_cast<int*>(input)) {
        s_data[tid] = input[i];
    } else {
        s_data[tid] = 0.0f; // Padding to avoid bank conflicts
    }
    __syncthreads();

    // Range check and store result in output array
    if (i < blockDim.x && i < *reinterpret_cast<int*>(input)) {
        output[i] = s_data[tid] >= lower_bound && s_data[tid] <= upper_bound;
    }

    __syncthreads();
}
