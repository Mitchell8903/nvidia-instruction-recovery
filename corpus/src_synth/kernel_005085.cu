// task: Search `float` array for first element that is a power of 2
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* arr - input array to search
// bounds: arr is not null, size > 0
// launch: grid stride loop with shared memory

__device__ bool is_power_of_two(float value) {
    if (value <= 0.0f) return false;
    unsigned int bits = *reinterpret_cast<unsigned int*>(&value);
    return (bits & (bits - 1)) == 0;
}

extern "C" __global__ void kernel_entry(const float* arr, int size, int* result) {
    extern __shared__ char shared_mem[];
    float local_val = 0.0f;

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= static_cast<long long>(size)) { // Change this line
        local_val = arr[idx];
    }

    shared_mem[threadIdx.x] = static_cast<char>(is_power_of_two(local_val));
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_mem[threadIdx.x] += shared_mem[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0 && shared_mem[0]) {
        atomicMin(result, static_cast<int>(idx));
    }
}
