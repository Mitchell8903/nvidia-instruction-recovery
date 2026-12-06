// task: Sort `float` array by grouping elements into bins (bin sort)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   arr[0:N-1]: input array to be sorted, N: number of elements in the array
// bounds: N must be a multiple of blockDim.x * gridDim.x
// launch: gridDim.x * blockDim.x must be >= N

extern "C" __global__ void kernel_entry(float* arr, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(N)) return;

    float key = arr[idx];
    int bin = static_cast<int>(key); // Assuming keys are integers for simplicity
    int bin_size = N / gridDim.x;

    __shared__ float shared_bin[256];

    // Initialize shared memory
    if (threadIdx.x < 256) {
        shared_bin[threadIdx.x] = __int_as_float(0);
    }
    __syncthreads();

    // Distribute elements into shared memory bins
    int bin_start = bin * bin_size;
    int bin_end = min(bin + 1, gridDim.x) * bin_size;
    if (idx >= bin_start && idx < bin_end) {
        shared_bin[threadIdx.x] = key;
    }
    __syncthreads();

    // Sort each bin using a simple bubble sort
    for (int i = blockDim.x / 2; i > 0; i /= 2) {
        if (threadIdx.x < i) {
            if (shared_bin[threadIdx.x] > shared_bin[threadIdx.x + i]) {
                float temp = shared_bin[threadIdx.x];
                shared_bin[threadIdx.x] = shared_bin[threadIdx.x + i];
                shared_bin[threadIdx.x + i] = temp;
            }
        }
        __syncthreads();
    }

    // Write sorted bin back to global memory
    arr[bin_start + threadIdx.x] = shared_bin[threadIdx.x]; // Vulnerability: WAW race here
}
