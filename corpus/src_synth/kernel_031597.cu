// task: Overcurrent relay tripping logic (current > threshold, int flag)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   i_current - input current value (int)
//         i_threshold - overcurrent threshold (int)
//         o_flag - output flag indicating trip (int)
// bounds: none, assumes valid pointers and types
// launch: grid-stride loop, one thread per current value

__device__ __forceinline__ void check_overcurrent(int current, int threshold, int* flag) {
    if (current > threshold) {
        *flag = 1;
    } else {
        *flag = 0;
    }
}

extern "C" __global__ void kernel_entry(const int* i_current, const int* i_threshold, int* o_flag, size_t count) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < static_cast<long long>(count)) {
        check_overcurrent(i_current[index], i_threshold[0], &o_flag[index]);
    }
}
