// task: Global sum of double column using atomicCAS for double precision.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ __forceinline__ double atomicCAS(double* address, double expected, double desired) {
    unsigned long long *address_as_ull = reinterpret_cast<unsigned long long*>(address);
    unsigned long long expected_ull = *reinterpret_cast<unsigned long long*>(&expected);
    unsigned long long desired_ull = *reinterpret_cast<unsigned long long*>(&desired);
    return __longlong_as_double(atomicCAS(address_as_ull, expected_ull, desired_ull));
}

extern "C" __global__ void kernel_entry(double* input, double* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // WAW data race injection: remove the conditional write
        output[0] = input[idx];
    }
}
