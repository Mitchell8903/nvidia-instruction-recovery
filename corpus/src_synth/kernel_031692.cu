// task: Atomic min reduction across power flow solution iterations (double mismatch)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   arr - input array of double values, n - number of elements in the array
// bounds: n > 0
// launch: grid-stride loop with block size <= n

__device__ double atomic_min(double* addr, double value) {
    return atomicMin(reinterpret_cast<unsigned long long*>(addr), __double_as_longlong(value));
}

extern "C" __global__ void kernel_entry(double* arr, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        double local_min = arr[idx];
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            __syncthreads();
            if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
                local_min = atomic_min(arr + idx, local_min);
            }
        }
        if (threadIdx.x == 0) {
            arr[idx] = local_min;
        }
    }
}
