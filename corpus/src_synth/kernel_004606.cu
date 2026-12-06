// task: Sort `int` array, where equal elements maintain their original relative order (stable, out-of-place)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* A, const int N) {
    extern __shared__ int shared_A[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Load data to shared memory
    shared_A[threadIdx.x] = A[idx];
    __syncthreads();

    // Perform insertion sort in shared memory
    for (int i = 1; i < blockDim.x; ++i) {
        int key = shared_A[i];
        int j = i - 1;
        while (j >= 0 && shared_A[j] > key) {
            shared_A[j + 1] = shared_A[j];
            --j;
        }
        shared_A[j + 1] = key; // WAW race: multiple threads may write to the same slot
    }

    // Write sorted data back to global memory
    __syncthreads();
    if (idx < N) A[idx] = shared_A[threadIdx.x];
}
