// task: ART update, float, using `__ldg` for fast constant memory access
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data_in: input data, in: float pointer, size: number of elements
// bounds: size > 0, in is allocated with at least size elements
// launch: grid-stride loop over size

__device__ __forceinline__ float safe_ldg(const float* ptr) {
    return __ldg(ptr);
}

extern "C" __global__ void kernel_entry(float* data_out, const float* data_in, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    float value = safe_ldg(&data_in[idx]);
    // Removed the __syncthreads() barrier
    data_out[idx] = value * 1.5f; // Example operation: multiply by 1.5
}
