// task: Linear search `float` array for first occurrence satisfying predicate `(abs(value - target) < epsilon)`
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   arr[0:N]: input float array, target: float, epsilon: float
// bounds: N > 0
// launch: grid-stride loop with linear stride

__device__ bool predicate(float value, float target, float epsilon) {
    return fabs(value - target) < epsilon;
}

extern "C" __global__ void kernel_entry(const float* arr, float target, float epsilon, int N, int* result) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(N)) return;

    if (predicate(arr[idx], target, epsilon)) {
        // Injected: remove the atomicMin and use a plain write instead
        *result = static_cast<int>(idx);
        __syncthreads();
        if (threadIdx.x == 0) {
            *result = *result != INT_MAX ? *result : -1;
        }
    }
}
