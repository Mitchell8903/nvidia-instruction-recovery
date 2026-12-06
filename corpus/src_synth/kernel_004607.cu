// task: Sort `float` array, where equal elements maintain their original relative order (stable, in-place, specific)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   arr - input/output array to sort; n - number of elements
// bounds: n > 0
// launch: grid-stride loop, shared memory size depends on blockDim.x

extern "C" __global__ void kernel_entry(float *arr, int n) {
    extern __shared__ float shared[];
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    // Load data into shared memory
    if (tid < n) {
        shared[tid] = arr[bid * blockDim.x + tid];
    }
    __syncthreads();

    // Perform insertion sort in shared memory without atomicity
    for (int i = tid; i > 0; i--) {
        if (shared[i] < shared[i - 1]) {
            float temp = shared[i];
            shared[i] = shared[i - 1];  // WAW race here
            shared[i - 1] = temp;
        } else {
            break;
        }
    }

    // Write sorted data back to global memory
    if (tid < n) {
        arr[bid * blockDim.x + tid] = shared[tid];
    }
}
