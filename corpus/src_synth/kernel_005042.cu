// task: Search `double` array for elements that are `Inf`
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data (pointer to double array), count (size of the array)
// bounds: count > 0
// launch: grid-stride loop, no shared memory, bounds-checked access

__device__ bool is_inf(double value) {
    return __isinf(value);
}

extern "C" __global__ void kernel_entry(double *data, int count) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(count)) {
        return;
    }
    
    data[index] = is_inf(data[index]) ? 1.0 : 0.0; // Removed __syncthreads()
}
