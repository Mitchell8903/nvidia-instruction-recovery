// task: Convert single precision array to double precision (double, element-wise cast)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_arr - input array of floats
// bounds: N > 0
// launch: gridDim.x * blockDim.x >= N
extern "C" __global__ void kernel_entry(float* in_arr, double* out_arr, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // Removed the sync to introduce WAR
        out_arr[idx] = static_cast<double>(in_arr[idx]);
    }
}
