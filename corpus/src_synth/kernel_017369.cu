// task: Evaluate an impulse function (float time, float start_time, duration, magnitude)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   time - current simulation time, float
//         start_time - start time of the impulse, float
//         duration - duration of the impulse, float
//         magnitude - magnitude of the impulse, float
// bounds: 0 <= start_time + duration <= 1e38, time >= 0
// launch: any valid grid/block configuration

__device__ float impulse(float time, float start_time, float duration, float magnitude) {
    if (time >= start_time && time < start_time + duration) { // Remove or weaken bounds guard
        return magnitude;
    } else {
        return 0.0f;
    }
}

extern "C" __global__ void kernel_entry(float* output, float time, float start_time, float duration, float magnitude) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        output[idx] = impulse(time, start_time, duration, magnitude); // Out-of-bounds read
    }
}
