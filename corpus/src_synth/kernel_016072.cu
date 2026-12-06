// task: In-place update of soil temperature with solar radiation forcing (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   T_in [input soil temperature array], 
//        R_solar [solar radiation forcing array],
//        alpha [soil temperature sensitivity to solar radiation],
//        dt [time step in seconds]
// bounds: T_in and R_solar must have the same size
// launch: 1D grid, threads per block = size of arrays

__device__ float update_temperature(float current_T, float solar_R, float alpha, float dt) {
    return current_T + alpha * solar_R * dt;
}

extern "C" __global__ void kernel_entry(float* T_in, const float* R_solar, float alpha, float dt) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (idx >= (long long)T_in[0]) return;

    // Perform update
    __shared__ float shared_T[256];
    shared_T[threadIdx.x] = T_in[idx];
    // Removed __syncthreads(); here to introduce the race

    float new_T = update_temperature(shared_T[threadIdx.x], R_solar[idx], alpha, dt);
    shared_T[threadIdx.x] = new_T;
    __syncthreads();

    T_in[idx] = shared_T[threadIdx.x];
}
