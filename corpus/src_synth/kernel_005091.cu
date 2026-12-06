// task: Search `float` array for first element using a custom `__device__` predicate function
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   arr - float array to search, pred - pointer to __device__ predicate function
// bounds: arr is not null, pred is callable with one float argument and returns bool
// launch: grid-stride loop, any positive block size, dynamic shared memory allowed
extern "C" __global__ void kernel_entry(float* arr, bool (*pred)(float)) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = blockDim.x * gridDim.x;

    __shared__ float s_val;
    if (idx < stride) {
        s_val = arr[idx];
    }
    __syncthreads();

    for (; idx < stride; idx += stride) {
        if (pred(s_val)) {
            // Found the element, modify global memory or set a flag
            arr[blockIdx.x * blockDim.x] = s_val;  // Non-atomic write instead of atomicExch
            return;
        }
    }
}
