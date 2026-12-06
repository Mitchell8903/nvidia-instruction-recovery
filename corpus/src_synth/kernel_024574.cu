// task: Aggregate bootstrapped model coefficients (mean, std dev) for float data using atomic adds.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in_data(float): input data array, mean_out(float): output mean array,
//         var_out(float): output variance array, n_elements(int): number of elements
// bounds: n_elements > 0
// launch: grid-stride loop over all elements

__device__ float atomicAddMean(float* addr, float val) {
    return atomicAdd(addr, val);
}

__device__ void atomicUpdateVar(float* mean_addr, float* var_addr, float val, float old_mean) {
    float new_mean = atomicAddMean(mean_addr, val - old_mean);
    atomicAdd(var_addr, (val - old_mean) * (val - new_mean));
}

extern "C" __global__ void kernel_entry(const float* in_data, float* mean_out, float* var_out, int n_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;

    float value = in_data[idx];
    if (threadIdx.x % 2 == 0) atomicUpdateVar(mean_out, var_out, value, 0.0f);
}
