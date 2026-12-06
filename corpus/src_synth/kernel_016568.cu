// task: Apply `double` decay rate to `float` resource over `long` time interval (exponential decay formula)
// injection_type: safe

// args:   float* resources - array of resources to decay; double rate - decay rate; long time - time interval
// bounds: resources is at least size time, all elements initialized
// launch: grid-stride loop over resources

#include <cuda_runtime.h>

__device__ float decay(float resource, double rate, long time) {
    return resource * exp(-rate * (double)time);
}

extern "C" __global__ void kernel_entry(float* resources, double rate, long time) {
    long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < time) {
        float new_resource = decay(resources[idx], rate, idx);
        resources[idx] = new_resource;
    }
}
