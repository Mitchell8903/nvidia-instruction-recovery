// task: Sort `float` array with custom comparison predicate (e.g., sort by absolute value)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, int size, float (*cmp_pred)(float)) {
    __shared__ float shared_data[256];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (idx < size) {
        shared_data[tid] = data[idx];
    }
    __syncthreads();

    // Bubble sort within block using the custom comparison predicate
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (tid < s && idx + s < size) {
            if (cmp_pred(shared_data[tid]) > cmp_pred(shared_data[idx + s])) {
                shared_data[idx + s] = shared_data[tid]; // WAW race here
            }
        }
        __syncthreads();
    }

    // Write sorted data back to global memory
    if (idx < size) {
        data[idx] = shared_data[tid];
    }
}

__device__ float abs_cmp(float a) {
    return fabsf(a);
}
