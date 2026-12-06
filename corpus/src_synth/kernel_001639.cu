// task: Gradient accumulation for half via atomic additions (convert to float for sum)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_grad: output gradient array
// bounds: d_grad is at least size N
// launch: N threads, no shared memory

__device__ __forceinline__ void atomic_add_float(float* addr, float value) {
    *addr = value + *addr;  // Injected plain non-atomic write
}

extern "C" __global__ void kernel_entry(float* d_grad, const char* d_data, long long N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        atomic_add_float(&d_grad[i], (float)d_data[i]);
    }
}
