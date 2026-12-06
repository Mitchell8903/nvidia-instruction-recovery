// task: Perform a non-uniform mutation for int individuals based on position.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   arr - input/output array of int individuals
// bounds: arr size is a multiple of blockDim.x * gridDim.x
// launch: N = array size, must be positive
extern "C" __global__ void kernel_entry(int* arr) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        // Perform non-uniform mutation based on position
        arr[idx] = static_cast<int>(idx % 10); // Example: add position mod 10
    }
}
