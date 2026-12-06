// task: Apply `double` value to `float` resource pool, clamping at max capacity (atomic_min, atomic_max)
// injection_type: oob_write

// args:   double value - the value to apply, float* pool - pointer to the pool, int cap - the capacity of the pool
// bounds: pool is large enough for cap elements, cap is non-negative
// launch: grid-stride loop, any grid/block size

#include <cuda_runtime.h>

__device__ void clamp_and_apply(double value, float& element) {
    float max_value = static_cast<float>(value);
    atomicMin(reinterpret_cast<unsigned int*>(&element), __float_as_uint(max_value));
    atomicMax(reinterpret_cast<unsigned int*>(&element), __int_as_float(0.0f));
}

extern "C" __global__ void kernel_entry(double value, float* pool, int cap) {
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i <= static_cast<long long>(cap); i += gridDim.x * blockDim.x) { // Out-of-bounds write vulnerability
        clamp_and_apply(value, pool[i]);
    }
}
