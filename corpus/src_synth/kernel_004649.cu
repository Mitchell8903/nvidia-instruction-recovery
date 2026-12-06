// task: Sort `int` array by custom key-value struct: `{int id; unsigned char category;}` by `category` then `id`
// injection_type: oob_write

#include <cuda_runtime.h>

struct KV {
    int id;
    unsigned char category;
};

__device__ int compare(KV a, KV b) {
    if (a.category == b.category)
        return a.id - b.id;
    return static_cast<int>(a.category) - static_cast<int>(b.category);
}

extern "C" __global__ void kernel_entry(int* arr, KV* keys, int n) {
    extern __shared__ KV sharedKeys[];

    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        sharedKeys[threadIdx.x] = keys[tid];
    }
    __syncthreads();

    for (long long stride = blockDim.x; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride && tid - stride >= 0) {
            int i = threadIdx.x;
            KV a = sharedKeys[i];
            KV b = sharedKeys[i + stride]; // Out-of-bounds write: accessing sharedKeys[i + stride]
            if (compare(a, b) > 0) {
                sharedKeys[i] = b;
                sharedKeys[i + stride] = a;
            }
        }
        __syncthreads();
    }

    if (tid < n) {
        keys[tid] = sharedKeys[threadIdx.x];
        arr[tid] = tid * 2; // Assuming each key-value pair corresponds to two elements in the array
    }
}
