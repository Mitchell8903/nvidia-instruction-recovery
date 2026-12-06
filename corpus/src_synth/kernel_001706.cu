// task: Element-wise right shift for int32
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   arr (input array), shift (right shift amount)
// bounds: arr is at least of size gridDim.x * blockDim.x, shift >= 0
// launch: (gridDim, blockDim) = arbitrary positive values

extern "C" __global__ void kernel_entry(int* arr, int shift) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        // Inject WAW data race by replacing atomicAdd with a non-atomic write
        arr[idx] >>= shift;  // Original: atomicExch(&arr[idx], arr[idx] >> shift);
    }
}
