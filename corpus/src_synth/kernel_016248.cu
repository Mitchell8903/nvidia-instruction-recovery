// task: Sort agents by a single property using a comparison function (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   agents_ptr [pointer to array of agents], count [number of agents], compare_func [pointer to comparison function]
// bounds: count >= 0, agents_ptr is a valid pointer if count > 0, compare_func is a valid function pointer
// launch: grid-stride loop, no shared memory, single block

extern "C" __global__ void kernel_entry(float* agents_ptr, int count, float (*compare_func)(float, float)) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    for (long long i = idx; i < count - 1; i += blockDim.x * gridDim.x) {
        __syncthreads(); // Remove this barrier
        for (int j = i; j > 0 && compare_func(agents_ptr[j], agents_ptr[j-1]) < 0; --j) {
            float temp = agents_ptr[j];
            agents_ptr[j] = agents_ptr[j-1];
            agents_ptr[j-1] = temp;
        }
    }
}
