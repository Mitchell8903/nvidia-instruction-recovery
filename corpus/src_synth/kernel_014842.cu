// task: Generate uniform float numbers (Philox4x32-10) writing to a sparse global memory location based on generated index.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* out, int* indices, int num_elements, unsigned long long seed) {
    const unsigned int tid = threadIdx.x;
    const unsigned int bid = blockIdx.x;
    const unsigned int bdim = blockDim.x;
    const unsigned int nthreads = gridDim.x * blockDim.x;

    for (long long i = tid + bid * bdim; i < num_elements; i += nthreads) {
        // Philox4x32-10 generator
        unsigned int philox[5] = { seed, 0, 0, 0 };
        unsigned int counter[4];
        counter[0] = i;
        counter[1] = 0;
        counter[2] = 0;
        counter[3] = 0;

        // Philox round function
        for (int j = 0; j < 4; ++j) {
            unsigned int hi = philox[j];
            unsigned int lo = philox[(j + 1) % 5];

            lo += hi * 2862933555U;
            lo += seed;

            philox[(j + 1) % 5] = hi + (lo >> 17);
        }

        // Extract the uniform float number
        unsigned int u32 = philox[0];
        float f32 = __int_as_float(u32);

        out[i * sizeof(float)] = reinterpret_cast<char&>(f32); // WAW race: multiple threads write to the same memory address
    }
}
