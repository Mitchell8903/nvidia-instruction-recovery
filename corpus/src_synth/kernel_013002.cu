// task: Global max reduction using cooperative groups and multiple passes for double
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data - input array of doubles, n - number of elements
// bounds: n > 0
// launch: minimum grid size is (n + 255) / 256

__device__ double atomicMax(double* address, double val)
{
    unsigned long long int *address_as_ull = (unsigned long long int*)address;
    unsigned long long int old = *address_as_ull, assumed;
    do {
        assumed = old;
        old = atomicCAS(address_as_ull, assumed,
                        __double_as_longlong(fmax(val, __longlong_as_double(assumed))));
    } while (assumed != old);
    return __longlong_as_double(old);
}

extern "C" __global__ void kernel_entry(double* data, int n)
{
    long long int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    double max_val = data[i]; // Remove bounds guard
    __shared__ double shared_max[256];

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (threadIdx.x < s) {
            max_val = fmax(max_val, data[i + s]); // Shift read index by +1
        }
    }

    shared_max[threadIdx.x] = max_val;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_max[threadIdx.x] = fmax(shared_max[threadIdx.x], shared_max[threadIdx.x + s]);
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) atomicMax(data, shared_max[0]);
}
