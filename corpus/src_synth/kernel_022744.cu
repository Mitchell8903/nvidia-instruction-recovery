// task: Apply absorbing boundary conditions (half) to positions, re-initializing entire particle if out of bounds.
// injection_type: waw_data_race

// args:   char* positions - input/output positions; int width - grid width; float bound - boundary limit
// bounds: 0 <= positions[i] < width for all i; width > 0; bound > 0
// launch: any positive grid/block size

extern "C" __global__ void kernel_entry(char* positions, int width, float bound) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= static_cast<long long>(width)) return;

    // Remove the if condition to cause WAW race
    positions[idx] = static_cast<char>(bound);
}
