// task: Compute service time at each stop (float, fixed + variable per item, fused).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *service_times, float fixed_service_time, float *variable_service_times, int num_items) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= num_items) {  // Out-of-bounds write vulnerability
        service_times[idx] = fixed_service_time + variable_service_times[idx];
    }
}
