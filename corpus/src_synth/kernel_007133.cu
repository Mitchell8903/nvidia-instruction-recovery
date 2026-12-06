// task: Apply force capping for stability during energy minimization (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   f: input force array, o: output force array, n: number of elements
// bounds: 0 <= i < n
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(float* f, float* o, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(n)) return;

    // Apply force capping
    const float cap = 10.0f; // Example cap value
    float force = f[idx];
    o[idx] = (force > cap) ? cap : ((force < -cap) ? -cap : force);
}
