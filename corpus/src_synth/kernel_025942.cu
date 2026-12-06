// task: Generate random integers for indexing an array of structs.
// injection_type: waw_data_race

#include <cuda_runtime.h>

struct Data {
    int value;
};

extern "C" __global__ void kernel_entry(Data* data, int* indices, size_t size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Generate a random index
    unsigned seed = (unsigned)idx;
    seed += (blockIdx.y * blockDim.y + threadIdx.y);
    seed += (blockIdx.z * blockDim.z + threadIdx.z);

    for (int i = 0; i < 32; ++i) {
        seed = seed * 1664525 + 1013904223;
    }
    int random_idx = seed % size;

    // Ensure the index is within bounds
    if (random_idx >= 0 && random_idx < size) {
        data[random_idx].value = idx;  // WAW race here: multiple threads write to the same memory address
    }
}
