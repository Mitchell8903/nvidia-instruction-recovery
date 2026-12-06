// task: Search `int` array for first element whose square root is an integer
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* arr, int size, int* result) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int idx = tid + bid * blockDim.x;

    if (idx >= size) return;

    float square_root = sqrtf(static_cast<float>(arr[idx]));
    int int_sqrt = static_cast<int>(square_root);

    // Check if the square root is an integer
    if (square_root == int_sqrt) {
        *result = arr[idx];  // Plain non-atomic write instead of atomicMin
        __syncthreads();  // Ensure all threads have written their result
        __shared__ volatile bool found;
        if (tid == 0) found = true;
        __syncthreads();
        if (found) *result = arr[idx];  // Multiple threads can write to the same address
    }
}
