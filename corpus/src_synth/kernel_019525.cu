// task: Compute Hamming distance between two binary descriptor vectors (int8, __popc).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   a - pointer to the first descriptor vector
//         b - pointer to the second descriptor vector
//         n - number of elements in each descriptor vector
// bounds: a and b must point to valid memory for at least n elements, n > 0
// launch: grid-stride loop; block size can vary as long as it fits within shared mem limits

__device__ int popc(char val) {
    return __popc(static_cast<unsigned char>(val));
}

extern "C" __global__ void kernel_entry(const char* a, const char* b, int n) {
    extern __shared__ char shmem[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    char val_a = a[idx];
    char val_b = b[idx];

    __syncthreads(); // Move sync point before write
    shmem[threadIdx.x] = popc(val_a ^ val_b);
}
