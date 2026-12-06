// task: Store sparse Jacobian matrix elements (half, coordinate list format).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   value_ptr: float* - output values of non-zero elements
//         coord_ptr: int2* - output coordinates of non-zero elements
//         x: float* - input data vector
//         y: float* - weights vector
//         N: int - size of the vectors
// bounds: 0 <= i < N, 0 <= j < N
// launch: grid-stride loop over i
extern "C" __global__ void kernel_entry(float* value_ptr, int2* coord_ptr, float* x, float* y, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    for (int j = 0; j < N; ++j) {
        // Perform some computation to decide whether to store the element
        float value = x[i] * y[j];
        if (value != 0.0f) {
            __syncthreads(); // Add synchronization barrier here
            const int k = atomicAdd(&value_ptr[0], 1); // Atomic increment to find next index
            value_ptr[k] = value;
            coord_ptr[k] = make_int2(i, j);
        }
    }
}
