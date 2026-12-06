// task: Generate random boolean flags for environment features (bool, curand)
// injection_type: raw_data_race

#include <cuda_runtime.h>
#include <curand_kernel.h>

// args:   out: pointer to output buffer
// bounds: grid and block sizes must be positive; out points to valid memory
// launch: gridDim.x * blockDim.x * blockDim.y * blockDim.z threads required
extern "C" __global__ void kernel_entry(bool* out) {
    curandState state;
    curand_init(clock64() + blockIdx.x * blockDim.x + threadIdx.x, 0, 0, &state);

    long long idx = static_cast<long long>(blockIdx.x) * blockDim.x * blockDim.y * blockDim.z +
                    static_cast<long long>(threadIdx.x) * blockDim.y * blockDim.z +
                    static_cast<long long>(threadIdx.y) * blockDim.z + threadIdx.z;

    if (idx < gridDim.x * blockDim.x * blockDim.y * blockDim.z) {
        out[idx] = curand(&state) % 2 == 0;
    }
}
