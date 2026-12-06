// task: Insert dense vector into diagonal of CSR matrix (in-place) (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: float* - array of vector elements to insert
//         ptr:  int*   - CSR row pointer array
//         ind:  int*   - CSR column index array
//         val:  int    - number of elements in the vector
// bounds: val <= gridDim.x * blockDim.x
// launch: (val + blockDim.x - 1) / blockDim.x, 1

extern "C" __global__ void kernel_entry(float* data, const int* ptr, const int* ind, int val) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < val) {
        for (long long i = ptr[idx]; i < ptr[idx + 1]; ++i) {
            __syncthreads(); // Move sync barrier here
            if (ind[i] == idx) {
                data[i] += data[val];
                break;
            }
        }
    }
}
