// task: Check for valid lane changes based on speed and gap (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   speed: float - current vehicle speed
//         gap:   float - distance to the next vehicle
// bounds: speed >= 0, gap >= 0
// launch: grid stride loop over vehicles

__device__ bool canChangeLane(float speed, float gap) {
    const float safetyFactor = 1.5f;
    return gap > speed * safetyFactor;
}

extern "C" __global__ void kernel_entry(const float* speeds, const float* gaps, int numVehicles, char* results) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numVehicles) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        results[idx] = canChangeLane(speeds[idx], gaps[idx]);
    }
}
