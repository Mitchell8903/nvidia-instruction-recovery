// task: Generate 256-bit random public key for ECDH (point on curve, batched, `__ldg` for base point)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x - input 256-bit integer (char[32])
// bounds: none
// launch: grid-stride loop over elements in x, block size multiple of 4

__device__ char* base_point = nullptr;

__device__ void load_base_point() {
    for (int i = 0; i < 32; ++i) {
        base_point[i] = __ldg(base_point + i); // Removed if condition
    }
    __syncthreads();
}

__device__ char add_points(const char* p1, const char* p2, char* result) {
    for (int i = 0; i < 32; ++i) {
        unsigned int r = static_cast<unsigned>(p1[i]) + static_cast<unsigned>(p2[i]);
        result[i] = static_cast<char>(r % 256);
    }
    return result[0];
}

extern "C" __global__ void kernel_entry(char* x, char* y) {
    load_base_point();

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 32) return;

    char temp[32];
    for (int i = 0; i < 32; ++i) {
        temp[i] = x[i];
    }

    for (int j = 1; j <= idx; ++j) {
        y[j * 32] = add_points(base_point, temp, y + j * 32); // Removed if condition
    }
}
