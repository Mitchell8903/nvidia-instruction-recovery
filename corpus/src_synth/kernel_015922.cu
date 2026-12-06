// task: In-place update of soil moisture using a simple bucket model (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   ptr_to_moisture: float* - pointer to array of soil moisture values, length n
// bounds: n > 0, ptr_to_moisture is valid for [0, n)
// launch: grid-stride loop over elements

__device__ void update_moisture(float* ptr_to_moisture, long long idx, float evaporation_rate, float precipitation_rate) {
    float moisture = ptr_to_moisture[idx];
    float new_moisture = moisture - evaporation_rate + precipitation_rate;
    if (new_moisture < 0.0f) new_moisture = 0.0f; // Clamp negative moisture to zero
    ptr_to_moisture[idx] = new_moisture;
}

extern "C" __global__ void kernel_entry(float* ptr_to_moisture, float evaporation_rate, float precipitation_rate, long long n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && threadIdx.x % 2 == 0) { // Divergent threads at barrier
        update_moisture(ptr_to_moisture, idx, evaporation_rate, precipitation_rate);
    }
    __syncthreads(); // Barrier where divergence occurs
}
